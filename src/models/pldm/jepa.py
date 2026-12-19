"""PLDM: Planning with Latent Dynamics Model (JEPA + VCReg / IDM / temporal align).

Architecture matches LeWM (ViT encoder + AR predictor). Collapse prevention follows
PLDM (arXiv:2502.14819): VICReg-style variance-covariance regularization, temporal
alignment, and inverse dynamics. Prediction MSE is always on (weight 1).

Default loss weights are from stable-worldmodel ``scripts/train/config/pldm.yaml``
(``temp_align`` / ``std`` / ``std_t`` / ``cov`` / ``cov_t`` / ``idm``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import einsum
from torch import nn

from src.models.lewm.jepa import DEFAULT_EMBED_DIM, JEPA
from src.models.lewm.module import MLP


""" Taken from https://github.com/galilai-group/stable-worldmodel/blob/main/stable_worldmodel/wm/loss.py """
""" But added time centering for the time covariance loss. """
class VCReg(torch.nn.Module):
    """Variance-Covariance Regularizer"""

    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = eps

    def _std_loss(self, z):
        z = z.transpose(0, 1)  # (T, B, D)
        std = (z.var(dim=1) + self.eps).sqrt()  # (T, D)
        std_loss = torch.mean(F.relu(1 - std), dim=-1)  # (T,)
        return std_loss

    def _cov_loss(self, z):
        B, T, D = z.shape
        z = z.transpose(0, 1)  # (T, B, D)
        cov = einsum(z, z, 't b i, t b j -> t i j') / (B - 1)  # (T, D, D)
        diag = einsum(cov, 't i i -> t i').pow(2).sum(dim=-1)  # (T,)
        cov_loss = (cov.pow(2).sum(dim=[-1, -2]) - diag).div(D**2 - D)  # (T,)
        return cov_loss

    def forward(self, z):
        """
        z: (B, T, D)
        """

        if z.dim() == 2:
            D = z.size(-1)
            z = z.view(-1, D)

        z_batch = z - z.mean(dim=0, keepdim=True)
        z_time = z - z.mean(dim=1, keepdim=True)

        return {
            'std_loss': self._std_loss(z_batch).mean(),
            'std_t_loss': self._std_loss(z_time.transpose(0, 1)).mean(),
            'cov_loss': self._cov_loss(z_batch).mean(),
            'cov_t_loss': self._cov_loss(z_time.transpose(0, 1)).mean(),
        }


class PLDM(JEPA):
    """LeWM-style JEPA trained with PLDM's multi-term regularizers."""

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
        action_dim=2,
        # Defaults from LeWorldModel paper Table 2 in the appendix..
        std_weight=18.0, # alpha
        cov_weight=12.0, # beta 
        temp_align_weight=0.2, # gamma
        std_t_weight=0.7, # zeta
        cov_t_weight=0.0, # nu
        idm_weight=0.0, # mu
        vcreg_eps=1e-4,
        idm_hidden_dim=512,
    ):
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj or nn.Identity(),
            history_size=history_size,
            num_preds=num_preds,
            sigreg_weight=0.0,
            embed_dim=embed_dim,
        )
        self.temp_align_weight = temp_align_weight
        self.std_weight = std_weight
        self.std_t_weight = std_t_weight
        self.cov_weight = cov_weight
        self.cov_t_weight = cov_t_weight
        self.idm_weight = idm_weight
        
        self.vc_reg = VCReg(eps=vcreg_eps)
        
        # IDM MLP: 2D -> 512 -> A (LayerNorm + GELU); concat order [z_t; z_{t+1}] as in vladisai/PLDM.
        self.idm = MLP(
            input_dim=embed_dim * 2,
            hidden_dim=idm_hidden_dim,
            output_dim=action_dim,
            norm_fn=nn.LayerNorm,
            act_fn=nn.GELU,
        )

    def train_step(self, batch):
        info = self._batch_to_info(batch)
        info['action'] = torch.nan_to_num(info['action'], nan=0.0)
        output = self.encode(info)
        emb = output['emb']
        act_emb = output['act_emb']
        ctx_emb = emb[:, : self.history_size]
        ctx_act = act_emb[:, : self.history_size]
        tgt_emb = emb[:, self.num_preds :]
        
        # orward prediction and Loss
        pred_emb = self.predict(ctx_emb, ctx_act)
        pred_loss = F.mse_loss(pred_emb, tgt_emb)

        # nverse Dynamics Model (IDM)
        # Chronological order for state transitions: (past || future) -> action
        idm_in = torch.cat([emb[:, :-1], emb[:, 1:]], dim=-1)
        act_pred = self.idm(idm_in)
        idm_loss = F.mse_loss(act_pred, info['action'][:, :-1].float())

        # Temporal Alignment
        temp_align_loss = F.mse_loss(emb[:, :-1], emb[:, 1:])
        
        # Variance-Covariance Regularization
        vc = self.vc_reg(emb)

        # Total Loss Aggregation
        loss = (
            pred_loss
            + self.temp_align_weight * temp_align_loss
            + self.std_weight * vc['std_loss']
            + self.std_t_weight * vc['std_t_loss']
            + self.cov_weight * vc['cov_loss']
            + self.cov_t_weight * vc['cov_t_loss']
            + self.idm_weight * idm_loss
        )
        
        return emb, {
            'loss': loss,
            'pred_loss': pred_loss,
            'temp_align_loss': temp_align_loss,
            'std_loss': vc['std_loss'],
            'std_t_loss': vc['std_t_loss'],
            'cov_loss': vc['cov_loss'],
            'cov_t_loss': vc['cov_t_loss'],
            'idm_loss': idm_loss,
        }
