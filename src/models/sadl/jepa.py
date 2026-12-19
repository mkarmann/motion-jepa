# Copied from https://github.com/zju3dv/SADL commit dc19e23622091251d84ce31cf69b6f8c9e5c493c
#
# MIT License
#
# Copyright (c) 2026 Junhan Sun, Hao Zhao, and Guofeng Zhang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""LeWM backbone with the SADL loss for collapse prevention."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from src.models.lewm.jepa import DEFAULT_EMBED_DIM, JEPA


class _SADLSigReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer."""

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        proj32 = proj.float()
        directions = torch.randn(
            proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32
        )
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        x_t = (proj32 @ directions).unsqueeze(-1) * self.t
        error = (
            (x_t.cos().mean(-3) - self.phi).square()
            + x_t.sin().mean(-3).square()
        )
        statistic = (error @ self.weights) * proj32.size(-2)
        return statistic.mean().to(dtype=proj.dtype)


def _check_positive_slogdet(sign: torch.Tensor, message: str) -> None:
    if os.environ.get("INTACT_SKIP_SLOGDET_CHECKS", "0") == "1":
        return
    if not bool((sign > 0).detach()):
        raise FloatingPointError(message)


def _capacity_fast_linalg_enabled() -> bool:
    return (
        os.environ.get(
            "INTACT_CAPACITY_FAST_LINALG",
            os.environ.get("INTACT_SKIP_SLOGDET_CHECKS", "0"),
        )
        == "1"
    )


def _capacity_reuse_stats_enabled() -> bool:
    return os.environ.get("INTACT_CAPACITY_REUSE_STATS", "0") == "1"


def _capacity_cholesky(matrix: torch.Tensor) -> torch.Tensor:
    if _capacity_fast_linalg_enabled():
        return torch.linalg.cholesky_ex(matrix, check_errors=False)[0]
    return torch.linalg.cholesky(matrix)


def _aligned_joint_samples(
    h_cls: torch.Tensor, projected_latents: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if h_cls.ndim != 3 or projected_latents.ndim != 3:
        raise ValueError("Joint h/z regularizers require rank-3 representations")
    z_batch_first = projected_latents.transpose(0, 1)
    if h_cls.shape[:2] != z_batch_first.shape[:2]:
        raise ValueError(
            "h_cls and projected_latents must describe the same batch/time samples: "
            f"got {tuple(h_cls.shape)} and {tuple(projected_latents.shape)}"
        )
    return (
        h_cls.reshape(-1, h_cls.size(-1)).float(),
        z_batch_first.reshape(-1, z_batch_first.size(-1)).float(),
    )


def _capacity_spectrum_stats(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        powers = torch.linalg.eigvalsh(gram).clamp(0.0, 1.0)
        return powers.mean(), powers[: max(1, gram.size(0) // 4)].mean()


def _canonical_capacity_fraction(
    h_cls: torch.Tensor,
    projected_latents: torch.Tensor,
    *,
    ridge: float,
    snr: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical-capacity parameters")
    h, z = _aligned_joint_samples(h_cls, projected_latents)
    if h.size(0) < 2:
        raise ValueError("Canonical capacity requires at least two samples")
    h = h - h.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    denominator = float(h.size(0))
    covariance_h = h.T @ h / denominator
    covariance_z = z.T @ z / denominator
    covariance_hz = h.T @ z / denominator
    scale_h = covariance_h.diagonal().mean().clamp_min(eps)
    scale_z = covariance_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = _capacity_cholesky(covariance_h + ridge * scale_h * eye_h)
    chol_z = _capacity_cholesky(covariance_z + ridge * scale_z * eye_z)
    left_whitened = torch.linalg.solve_triangular(
        chol_h, covariance_hz, upper=False
    )
    canonical = torch.linalg.solve_triangular(
        chol_z, left_whitened.T, upper=False
    ).T
    if canonical.size(0) <= canonical.size(1):
        gram = canonical @ canonical.T
    else:
        gram = canonical.T @ canonical
    rank = gram.size(0)
    identity = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    sign, logdet = torch.linalg.slogdet(identity + snr * gram)
    _check_positive_slogdet(
        sign, "Canonical-capacity matrix is not positive definite"
    )
    maximum = rank * math.log1p(snr)
    fraction = (logdet / maximum).clamp(0.0, 1.0)
    mean_power, weakest_quartile = _capacity_spectrum_stats(gram)
    return fraction, mean_power, weakest_quartile


def _capacity_stats_from_flat(flat: torch.Tensor) -> dict[str, torch.Tensor]:
    if flat.ndim != 2:
        raise ValueError("Capacity statistics require a rank-2 flattened tensor")
    if flat.size(0) < 2:
        raise ValueError("Capacity statistics require at least two samples")
    centered = flat - flat.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / float(flat.size(0))
    return {"flat": flat, "centered": centered, "covariance": covariance}


def _canonical_capacity_fraction_from_stats(
    h_stats: dict[str, torch.Tensor],
    z_stats: dict[str, torch.Tensor],
    *,
    ridge: float,
    snr: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = h_stats["centered"]
    z = z_stats["centered"]
    covariance_h = h_stats["covariance"]
    covariance_z = z_stats["covariance"]
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical-capacity parameters")
    if h.size(0) != z.size(0):
        raise ValueError("Canonical capacity requires aligned h/z samples")
    covariance_hz = h.T @ z / float(h.size(0))
    scale_h = covariance_h.diagonal().mean().clamp_min(eps)
    scale_z = covariance_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = _capacity_cholesky(covariance_h + ridge * scale_h * eye_h)
    chol_z = _capacity_cholesky(covariance_z + ridge * scale_z * eye_z)
    left_whitened = torch.linalg.solve_triangular(
        chol_h, covariance_hz, upper=False
    )
    canonical = torch.linalg.solve_triangular(
        chol_z, left_whitened.T, upper=False
    ).T
    if canonical.size(0) <= canonical.size(1):
        gram = canonical @ canonical.T
    else:
        gram = canonical.T @ canonical
    rank = gram.size(0)
    identity = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    sign, logdet = torch.linalg.slogdet(identity + snr * gram)
    _check_positive_slogdet(
        sign, "Canonical-capacity matrix is not positive definite"
    )
    maximum = rank * math.log1p(snr)
    fraction = (logdet / maximum).clamp(0.0, 1.0)
    mean_power, weakest_quartile = _capacity_spectrum_stats(gram)
    return fraction, mean_power, weakest_quartile


def _marginal_capacity_fraction(
    projected_latents: torch.Tensor,
    *,
    snr: float,
    eps: float,
) -> torch.Tensor:
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid marginal-capacity parameters")
    if projected_latents.ndim != 3:
        raise ValueError("Marginal capacity requires a rank-3 representation")
    with torch.autocast(device_type=projected_latents.device.type, enabled=False):
        values = (
            projected_latents.transpose(0, 1)
            .reshape(-1, projected_latents.size(-1))
            .float()
        )
        if values.size(0) < 2:
            raise ValueError("Marginal capacity requires at least two samples")
        centered = values - values.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / float(values.size(0))
        scale = covariance.diagonal().mean().clamp_min(eps)
        normalized = covariance / scale
        identity = torch.eye(
            normalized.size(0), device=normalized.device, dtype=normalized.dtype
        )
        sign, logdet = torch.linalg.slogdet(identity + snr * normalized)
        _check_positive_slogdet(
            sign, "Marginal-capacity matrix is not positive definite"
        )
        maximum = normalized.size(0) * math.log1p(snr)
        return (logdet / maximum).clamp(0.0, 1.0)


def _marginal_capacity_fraction_from_stats(
    stats: dict[str, torch.Tensor], *, snr: float, eps: float
) -> torch.Tensor:
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid marginal-capacity parameters")
    covariance = stats["covariance"]
    with torch.autocast(device_type=covariance.device.type, enabled=False):
        scale = covariance.diagonal().mean().clamp_min(eps)
        normalized = covariance / scale
        identity = torch.eye(
            normalized.size(0), device=normalized.device, dtype=normalized.dtype
        )
        sign, logdet = torch.linalg.slogdet(identity + snr * normalized)
        _check_positive_slogdet(
            sign, "Marginal-capacity matrix is not positive definite"
        )
        maximum = normalized.size(0) * math.log1p(snr)
        return (logdet / maximum).clamp(0.0, 1.0)


def _relative_excitation_capacity_fraction(
    values: torch.Tensor,
    *,
    snr: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid relative-excitation capacity parameters")
    if values.ndim != 3:
        raise ValueError("Relative-excitation capacity requires rank-3 values")
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = values.reshape(-1, values.size(-1)).float()
        if flat.size(0) < 2:
            raise ValueError(
                "Relative-excitation capacity requires at least two samples"
            )
        centered = flat - flat.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / float(flat.size(0))
        total_energy = flat.square().mean().clamp_min(eps)
        relative_covariance = covariance / total_energy
        identity = torch.eye(
            relative_covariance.size(0),
            device=relative_covariance.device,
            dtype=relative_covariance.dtype,
        )
        sign, logdet = torch.linalg.slogdet(
            identity + snr * relative_covariance
        )
        _check_positive_slogdet(
            sign, "Relative-excitation capacity matrix is not positive definite"
        )
        maximum = relative_covariance.size(0) * math.log1p(snr)
        capacity = (logdet / maximum).clamp(0.0, 1.0)
        centered_energy_fraction = (
            covariance.diagonal().mean() / total_energy
        ).clamp(0.0, 1.0)
    return capacity, centered_energy_fraction


def _relative_excitation_capacity_fraction_from_stats(
    stats: dict[str, torch.Tensor], *, snr: float, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid relative-excitation capacity parameters")
    covariance = stats["covariance"]
    flat = stats["flat"]
    with torch.autocast(device_type=covariance.device.type, enabled=False):
        total_energy = flat.square().mean().clamp_min(eps)
        relative_covariance = covariance / total_energy
        identity = torch.eye(
            relative_covariance.size(0),
            device=relative_covariance.device,
            dtype=relative_covariance.dtype,
        )
        sign, logdet = torch.linalg.slogdet(identity + snr * relative_covariance)
        _check_positive_slogdet(
            sign, "Relative-excitation capacity matrix is not positive definite"
        )
        maximum = relative_covariance.size(0) * math.log1p(snr)
        capacity = (logdet / maximum).clamp(0.0, 1.0)
        centered_energy_fraction = (
            covariance.diagonal().mean() / total_energy
        ).clamp(0.0, 1.0)
    return capacity, centered_energy_fraction


class CanonicalCapacityMatching(nn.Module):
    def __init__(
        self,
        output_regularizer: nn.Module,
        *,
        output_weight: float = 1.5,
        energy_temperature: float = 1.0,
        bridge_weight: float = 0.09,
        ridge: float = 1e-3,
        snr: float = 9.0,
        mode: str = "matching",
        demand_alpha: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if output_weight <= 0 or bridge_weight < 0 or energy_temperature <= 0:
            raise ValueError(
                "CCM weights must be non-negative and output scale/temperature positive"
            )
        if mode not in {
            "matching",
            "reference_matching",
            "reference_free_energy",
            "reference_excess_free_energy",
            "reference_excitation_free_energy",
            "reference_excitation_only_free_energy",
            "excitation_mincut_free_energy",
            "bregman_mincut_free_energy",
            "absolute",
            "conservation",
            "path_conservation",
            "path_free_energy",
            "mincut_free_energy",
            "free_energy",
            "partition_free_energy",
        }:
            raise ValueError(f"Unknown canonical-capacity mode: {mode}")
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError("demand_alpha must lie in [0, 1]")
        self.output_regularizer = output_regularizer
        self.output_weight = float(output_weight)
        self.energy_temperature = float(energy_temperature)
        self.bridge_weight = float(bridge_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.mode = mode
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self.register_buffer(
            "_output_collapse_reference",
            torch.tensor(float("nan"), dtype=torch.float32),
            persistent=False,
        )
        self._collapse_reference_valid = False

    def _apply(self, fn, recurse=True):
        self._collapse_reference_valid = False
        return super()._apply(fn, recurse=recurse)

    def _collapse_reference(self, values: torch.Tensor) -> torch.Tensor:
        cached = self._output_collapse_reference
        fast_linalg = _capacity_fast_linalg_enabled()
        if fast_linalg and self._collapse_reference_valid:
            return cached
        if bool(torch.isfinite(cached).detach()) and bool((cached > self.eps).detach()):
            self._collapse_reference_valid = True
            return cached
        devices = (
            [values.device.index]
            if values.device.type == "cuda" and values.device.index is not None
            else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            collapsed = torch.zeros(
                values.shape,
                device=values.device,
                dtype=torch.float32,
            )
            reference = self.output_regularizer(collapsed)
            if isinstance(reference, dict):
                reference = reference["loss"]
            reference = reference.float().reshape(())
        if not bool(torch.isfinite(reference).detach()) or not bool(
            (reference > self.eps).detach()
        ):
            raise ValueError(
                "reference_matching requires a finite positive complete-collapse "
                f"energy D(0), got {reference.item():.6g}"
            )
        self._output_collapse_reference.copy_(reference.detach())
        self._collapse_reference_valid = True
        return self._output_collapse_reference

    def forward(
        self,
        h_cls: torch.Tensor,
        projected_latents: torch.Tensor,
        *,
        output_loss: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        reuse_stats = (
            _capacity_reuse_stats_enabled()
            and self.mode == "reference_excitation_free_energy"
        )
        h_stats = None
        z_stats = None
        with torch.autocast(device_type=projected_latents.device.type, enabled=False):
            if reuse_stats:
                h_flat, z_flat = _aligned_joint_samples(
                    h_cls.float(), projected_latents.detach().float()
                )
                h_stats = _capacity_stats_from_flat(h_flat)
                z_stats = _capacity_stats_from_flat(z_flat)
                capacity, mean_power, weak_power = (
                    _canonical_capacity_fraction_from_stats(
                        h_stats,
                        z_stats,
                        ridge=self.ridge,
                        snr=self.snr,
                        eps=self.eps,
                    )
                )
            else:
                capacity, mean_power, weak_power = _canonical_capacity_fraction(
                    h_cls.float(),
                    projected_latents.detach().float(),
                    ridge=self.ridge,
                    snr=self.snr,
                    eps=self.eps,
                )
        if output_loss is None:
            output_loss = self.output_regularizer(projected_latents)
        if self.mode in {
            "reference_matching",
            "reference_free_energy",
            "reference_excess_free_energy",
            "reference_excitation_free_energy",
            "reference_excitation_only_free_energy",
        }:
            output_energy_scale = self._collapse_reference(projected_latents)
        else:
            output_energy_scale = output_loss.new_tensor(
                self.energy_temperature, dtype=torch.float32
            )
        output_health = (
            torch.exp(-output_loss.float() / output_energy_scale)
            .detach()
            .clamp(0.0, 1.0)
        )
        with torch.no_grad():
            if reuse_stats:
                output_capacity = _marginal_capacity_fraction_from_stats(
                    z_stats, snr=self.snr, eps=self.eps
                )
            else:
                output_capacity = _marginal_capacity_fraction(
                    projected_latents.detach(), snr=self.snr, eps=self.eps
                )
        if self.mode in {
            "reference_excitation_free_energy",
            "reference_excitation_only_free_energy",
            "excitation_mincut_free_energy",
            "bregman_mincut_free_energy",
        }:
            if reuse_stats:
                input_capacity, input_centered_energy_fraction = (
                    _relative_excitation_capacity_fraction_from_stats(
                        h_stats, snr=self.snr, eps=self.eps
                    )
                )
            else:
                input_capacity, input_centered_energy_fraction = (
                    _relative_excitation_capacity_fraction(
                        h_cls.float(), snr=self.snr, eps=self.eps
                    )
                )
        elif self.mode in {
            "path_conservation",
            "path_free_energy",
            "mincut_free_energy",
        }:
            input_capacity = _marginal_capacity_fraction(
                h_cls.float(), snr=self.snr, eps=self.eps
            )
        else:
            with torch.no_grad():
                input_capacity = _marginal_capacity_fraction(
                    h_cls.detach(), snr=self.snr, eps=self.eps
                )
        if self.mode not in {
            "reference_excitation_free_energy",
            "reference_excitation_only_free_energy",
            "excitation_mincut_free_energy",
            "bregman_mincut_free_energy",
        }:
            with torch.no_grad():
                _, input_centered_energy_fraction = (
                    _relative_excitation_capacity_fraction(
                        h_cls.detach(), snr=self.snr, eps=self.eps
                    )
                )
        with torch.no_grad():
            output_excitation_capacity, output_centered_energy_fraction = (
                _relative_excitation_capacity_fraction(
                    projected_latents.detach(), snr=self.snr, eps=self.eps
                )
            )
        path_capacity = input_capacity * capacity
        path_free_energy = -torch.log(path_capacity.clamp_min(self.eps))
        mincut_capacity = torch.minimum(input_capacity, capacity)
        mincut_free_energy = -torch.log(mincut_capacity.clamp_min(self.eps))
        output_capacity_free_energy = -torch.log(
            output_capacity.clamp_min(self.eps)
        )
        channel_free_energy = -torch.log(capacity.clamp_min(self.eps))
        partition_free_energy = math.log1p(self.snr) * (1.0 - capacity)
        output_free_energy = (output_loss.float() / output_energy_scale).detach()
        bridge_loss_override = None
        bregman_free_energy_extensive = None
        if self.mode in {"matching", "reference_matching"}:
            target_health = output_health
            capacity_gap = F.relu(target_health - capacity)
        elif self.mode == "conservation":
            target_health = output_capacity
            capacity_gap = F.relu(target_health - capacity)
        elif self.mode == "path_conservation":
            target_health = output_capacity
            capacity_gap = F.relu(target_health - path_capacity)
        elif self.mode == "path_free_energy":
            target_health = output_capacity
            capacity_gap = F.relu(
                path_free_energy - output_capacity_free_energy
            )
        elif self.mode == "mincut_free_energy":
            target_health = output_capacity
            capacity_gap = F.relu(
                mincut_free_energy - output_capacity_free_energy
            )
        elif self.mode in {"free_energy", "reference_free_energy"}:
            target_health = output_health
            capacity_gap = F.relu(channel_free_energy - output_free_energy)
        elif self.mode == "reference_excess_free_energy":
            target_health = (1.0 - output_free_energy).clamp(0.0, 1.0)
            capacity_gap = F.relu(1.0 - capacity - output_free_energy)
        elif self.mode in {
            "reference_excitation_free_energy",
            "reference_excitation_only_free_energy",
        }:
            external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)
            attainable_demand = output_excitation_capacity
            target_health = (
                external_demand.pow(1.0 - self.demand_alpha)
                * attainable_demand.pow(self.demand_alpha)
            )
            path_demand_free_energy = -torch.log(target_health + self.eps)
            bridge_supply = (
                input_capacity
                if self.mode == "reference_excitation_only_free_energy"
                else mincut_capacity
            )
            capacity_gap = F.relu(
                -torch.log(bridge_supply + self.eps) - path_demand_free_energy
            )
        elif self.mode == "excitation_mincut_free_energy":
            target_health = output_excitation_capacity
            capacity_gap = F.relu(
                torch.log(output_excitation_capacity + self.eps)
                - torch.log(mincut_capacity + self.eps)
            )
        elif self.mode == "bregman_mincut_free_energy":
            target_health = output_excitation_capacity
            capacity_gap = F.relu(target_health - mincut_capacity)
            capacity_nats_scale = target_health.new_tensor(
                projected_latents.size(-1) * math.log1p(self.snr)
            )
            demand = capacity_nats_scale * target_health + self.eps
            supply = capacity_nats_scale * mincut_capacity + self.eps
            bregman_free_energy_extensive = (
                demand * torch.log(demand / supply)
                - demand
                + supply
            ).clamp_min(0.0)
            bregman_free_energy_density = (
                bregman_free_energy_extensive / capacity_nats_scale
            )
            bridge_loss_override = torch.where(
                target_health > mincut_capacity,
                bregman_free_energy_density,
                torch.zeros_like(bregman_free_energy_density),
            )
        elif self.mode == "partition_free_energy":
            target_health = output_health
            capacity_gap = F.relu(partition_free_energy - output_free_energy)
        else:
            target_health = capacity.new_ones(())
            capacity_gap = F.relu(target_health - capacity)
        bridge_loss = (
            capacity_gap.square()
            if bridge_loss_override is None
            else bridge_loss_override
        )
        weighted_output = self.output_weight * output_loss
        weighted_bridge = self.bridge_weight * bridge_loss
        loss = weighted_output + weighted_bridge
        return {
            "loss": loss,
            "rvp_loss": weighted_bridge,
            "sigreg_loss": output_loss,
            "sigreg_potential": weighted_output,
            "joint_health": (-loss.detach()).exp(),
            "mean_std": capacity.detach(),
            "top_eigen_share": mean_power.detach(),
            "std_penalty": capacity_gap.detach(),
            "spectral_penalty": bridge_loss.detach(),
            "canonical_capacity": capacity.detach(),
            "canonical_mean_power": mean_power.detach(),
            "canonical_weak_quartile_power": weak_power.detach(),
            "capacity_gap": capacity_gap.detach(),
            "capacity_bregman_free_energy": (
                bridge_loss.detach()
                if self.mode == "bregman_mincut_free_energy"
                else bridge_loss.detach().new_zeros(())
            ),
            "capacity_bregman_free_energy_extensive": (
                bregman_free_energy_extensive.detach()
                if self.mode == "bregman_mincut_free_energy"
                else bridge_loss.detach().new_zeros(())
            ),
            "capacity_nats_scale": bridge_loss.detach().new_full(
                (), projected_latents.size(-1) * math.log1p(self.snr)
            ),
            "bridge_active": (capacity_gap > 0).to(capacity_gap.dtype).detach(),
            "output_health": output_health.detach(),
            "output_capacity": output_capacity.detach(),
            "output_excitation_capacity": output_excitation_capacity.detach(),
            "output_centered_energy_fraction": (
                output_centered_energy_fraction.detach()
            ),
            "input_capacity": input_capacity.detach(),
            "input_centered_energy_fraction": (
                input_centered_energy_fraction.detach()
            ),
            "path_capacity": path_capacity.detach(),
            "path_free_energy": path_free_energy.detach(),
            "mincut_capacity": mincut_capacity.detach(),
            "mincut_free_energy": mincut_free_energy.detach(),
            "output_capacity_free_energy": output_capacity_free_energy.detach(),
            "target_capacity": target_health.detach(),
            "external_demand": (
                (1.0 - output_free_energy).clamp(0.0, 1.0).detach()
            ),
            "attainable_demand": output_excitation_capacity.detach(),
            "demand_alpha": output_loss.new_full((), self.demand_alpha).detach(),
            "channel_free_energy": channel_free_energy.detach(),
            "partition_free_energy": partition_free_energy.detach(),
            "output_free_energy": output_free_energy.detach(),
            "output_regularizer_loss": output_loss.detach(),
            "output_collapse_reference": self._output_collapse_reference.detach(),
            "output_energy_scale": output_energy_scale.detach(),
            "vis_loss": output_loss.detach(),
            "output_energy_temperature": output_loss.new_full(
                (), self.energy_temperature
            ).detach(),
        }


class SADL(JEPA):
    """LeWM backbone with the SADL loss for collapse prevention."""

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        *,
        embed_dim=DEFAULT_EMBED_DIM,
        history_size=3,
        num_preds=1,
        sigreg_weight=0.015,
        sadl_lambda_s=0.01,
        sigreg=None,
    ):
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj or nn.Identity(),
            history_size=history_size,
            num_preds=num_preds,
            sigreg_weight=sigreg_weight,
            sigreg=sigreg,
            embed_dim=embed_dim,
        )
        self.sadl_lambda_s = float(sadl_lambda_s)
        self.regularizer = CanonicalCapacityMatching(
            sigreg if sigreg is not None else _SADLSigReg(knots=17, num_proj=1024),
            output_weight=self.sigreg_weight,
            bridge_weight=self.sadl_lambda_s,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )

    def encode(self, info):
        pixels = info["pixels"].float()
        batch_size = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        encoded = self.encoder(pixels, interpolate_pos_encoding=True)
        h_cls = encoded.last_hidden_state[:, 0]
        embedding = self.projector(h_cls)
        info["h_cls"] = rearrange(h_cls, "(b t) d -> b t d", b=batch_size)
        info["emb"] = rearrange(embedding, "(b t) d -> b t d", b=batch_size)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def train_step(self, batch):
        info = self._batch_to_info(batch)
        info["action"] = torch.nan_to_num(info["action"], nan=0.0)
        output = self.encode(info)
        emb = output["emb"]
        h_cls = output["h_cls"]
        act_emb = output["act_emb"]
        ctx_emb = emb[:, : self.history_size]
        ctx_act = act_emb[:, : self.history_size]
        tgt_emb = emb[:, self.num_preds :]
        pred_emb = self.predict(ctx_emb, ctx_act)
        pred_loss = (pred_emb.float() - tgt_emb.float()).square().mean()
        regularized = self.regularizer(h_cls, emb.transpose(0, 1))
        loss = pred_loss + regularized["loss"]
        return emb, {
            "loss": loss,
            "pred_loss": pred_loss,
            "sigreg_loss": regularized["sigreg_loss"],
            "sadl_loss": regularized["rvp_loss"],
        }