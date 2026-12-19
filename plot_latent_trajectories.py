"""Latent PCA figures for Pong, Dino, and Golf.

One PNG per environment. Same layout as the paper latent-trajectory figures:
  row 0: example images with the swept property highlighted
  rows 1+: one row per method, rainbow line of the first two PCA components

Methods are the seed-42 paper runs now stored under ``runs/``:
optimized checkpoints for the starred baselines, and the published
MotionJEPA checkpoint. SADL is not part of those paper figures.

Each column sweeps a single state dim with a 1k linspace on [0, 1].
All other dims stay at one random base state sampled per environment.
2-D attributes are split into X and Y columns. Panels share xlim/ylim
(-10, 10). The sweep is colored violet to red.

    uv run python plot_latent_trajectories.py
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.registry import registry_create_dataset
from src.models.lewm.jepa import JEPA
from src.utils import load_pretrained_model

RUNS = ROOT / 'runs'
OUT_DIR = ROOT / 'visualizations'

# (row label, run directory name under runs/)
METHODS = (
    ('SMWM*', '{env}_smwm_optimized_seed42'),
    ('LeWM*', '{env}_lewm_optimized_seed42'),
    ('LeWM-Detached*', '{env}_lewm-tgt-detach_optimized_seed42'),
    ('LeWM-Time*', '{env}_lewm-sigreg-time_optimized_seed42'),
    ('LeWM-Flat*', '{env}_lewm-sigreg-flattened_optimized_seed42'),
    ('PLDM*', '{env}_pldm_optimized_seed42'),
    ('MotionJEPA', '{env}_motionjepa_seed42'),
)

PONG_PROPERTIES = (
    ('Pong - Left Score', 6),
    ('Pong - Right Score', 7),
    ('Pong - Left Bat', 0),
    ('Pong - Right Bat', 1),
    ('Pong - Ball', slice(2, 4)),
)
GOLF_PROPERTIES = (
    ('Golf - Ball', slice(0, 2)),
    ('Golf - Cross', 2),
    ('Golf - Blue top', 4),
    ('Golf - Blue bot', 6),
    ('Golf - Green', 8),
    ('Golf - Wood', slice(10, 12)),
)
DINO_PROPERTIES = (
    ('Dino - Hearts', 5),
    ('Dino - Dino', 1),
    ('Dino - Cactus', 3),
    ('Dino - Sky', 7),
    ('Dino - Cloud 0', 0),
    ('Dino - Cloud 1', 8),
    ('Dino - Cloud 2', 9),
    ('Dino - Cloud height', 6),
)

DATASETS = (
    ('pong', PONG_PROPERTIES),
    ('golf', GOLF_PROPERTIES),
    ('dino', DINO_PROPERTIES),
)

N_SAMPLES = 1000
ENV_SEEDS = {
    'pong': 101,
    'golf': 7,
    'dino': 37,
}
XYLIM = (-10.0, 10.0)
ENCODE_BATCH = 256
DEVICE = os.environ.get('DEVICE', 'cuda:0' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 112
FIG_SCALE = 0.90
CELL = 2.55

SENSITIVITY_THRESHOLD = 0.6
SENSITIVITY_BLUR_SIGMA = 4.0
SENSITIVITY_POST_BLUR_THRESHOLD = 0.05
HIGHLIGHT_COLOR = np.array([0.25, 0.55, 1.0], dtype=np.float32)
HIGHLIGHT_ALPHA = 0.28
HIGHLIGHT_OUTLINE_ALPHA = 0.85
HIGHLIGHT_OUTLINE_WIDTH = 1


def as_slice(idx) -> slice:
    if isinstance(idx, slice):
        return idx
    return slice(int(idx), int(idx) + 1)


def expand_properties(properties):
    """One column per state dim. A 2-D slice always becomes X then Y."""
    out = []
    for title, idx in properties:
        sl = as_slice(idx)
        dims = list(range(sl.start if sl.start is not None else 0, sl.stop, sl.step or 1))
        if len(dims) == 2:
            out.append((f'{title} X', dims[0]))
            out.append((f'{title} Y', dims[1]))
        elif len(dims) == 1:
            out.append((title, dims[0]))
        else:
            raise ValueError(
                f'{title!r}: expected 1 or 2 state dims, got {len(dims)} from {idx!r}'
            )
    return tuple(out)


def run_dir_for(env: str, pattern: str) -> Path:
    path = RUNS / pattern.format(env=env)
    ckpt = path / 'pre_train' / 'model.pt'
    if not ckpt.is_file():
        raise FileNotFoundError(f'No checkpoint at {ckpt}')
    return path


def models_for(env: str):
    return tuple((name, run_dir_for(env, pattern)) for name, pattern in METHODS)


def sample_base_state(state_dim: int, seed: int) -> torch.Tensor:
    """Single Uniform[0, 1]^D base state used to freeze non-swept dims."""
    rng = np.random.default_rng(int(seed))
    return torch.from_numpy(rng.random(state_dim, dtype=np.float32))


def sweep_states(base_state: torch.Tensor, dim: int, n: int = N_SAMPLES) -> torch.Tensor:
    """Clone ``base_state`` for every row; only ``dim`` linspace 0→1."""
    states = base_state.detach().float().view(1, -1).repeat(n, 1).clone()
    states[:, int(dim)] = torch.linspace(0.0, 1.0, n)
    return states


def _gaussian_blur(map2d: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return map2d
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(map2d.astype(np.float64), ((radius, radius), (radius, radius)), mode='edge')
    tmp = np.apply_along_axis(lambda m: np.convolve(m, k, mode='valid'), axis=1, arr=padded)
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode='valid'), axis=0, arr=tmp)
    return out.astype(np.float32)


def highlight_from_sweep(orig_hwc: np.ndarray, var_imgs: np.ndarray) -> np.ndarray:
    """Blue overlay on pixels that change when the selected attribute is swept."""
    changed = (np.abs(orig_hwc - var_imgs) > 1e-6).any(axis=-1)
    delta = changed.astype(np.float32).mean(axis=0)
    dmax = float(delta.max())
    if dmax > 1e-8:
        delta = delta / dmax

    seed_mask = (delta > SENSITIVITY_THRESHOLD).astype(np.float32)
    soft = _gaussian_blur(seed_mask, SENSITIVITY_BLUR_SIGMA)
    mask = soft > SENSITIVITY_POST_BLUR_THRESHOLD

    w = max(1, int(HIGHLIGHT_OUTLINE_WIDTH))
    padded = np.pad(mask, w, mode='constant', constant_values=False)
    eroded = mask.copy()
    for dy in range(-w, w + 1):
        for dx in range(-w, w + 1):
            eroded &= padded[w + dy: w + dy + mask.shape[0], w + dx: w + dx + mask.shape[1]]
    outline = mask & ~eroded

    alpha = np.zeros(mask.shape, dtype=np.float32)
    alpha[mask] = HIGHLIGHT_ALPHA
    alpha[outline] = HIGHLIGHT_OUTLINE_ALPHA

    out_img = orig_hwc.copy()
    for c in range(3):
        out_img[..., c] = (1.0 - alpha) * out_img[..., c] + alpha * HIGHLIGHT_COLOR[c]
    return np.clip(out_img, 0.0, 1.0)


@torch.no_grad()
def encode_images(model, images: torch.Tensor, device: str) -> np.ndarray:
    """images: (N, C, H, W) in [0, 1] → (N, D) encoder embeddings.

    Uses the frame encoder and projector only. MotionJEPA.encode also runs the
    difference encoder on consecutive-frame deltas, which is empty for T=1.
    """
    model.eval()
    device = torch.device(device)
    use_amp = device.type == 'cuda'
    chunks = []
    for start in range(0, images.size(0), ENCODE_BATCH):
        batch = images[start: start + ENCODE_BATCH].to(device).float()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            emb = JEPA.encode(model, {'pixels': batch.unsqueeze(1)})['emb'][:, 0]
        chunks.append(emb.float().detach().cpu())
    return torch.cat(chunks, dim=0).numpy()


def pca_xy(emb: np.ndarray) -> np.ndarray:
    return PCA(n_components=2, svd_solver='full').fit_transform(emb)


def rainbow_line(ax, xy: np.ndarray) -> None:
    """Polyline colored by sweep progress (0=violet, 1=red)."""
    if len(xy) < 2:
        return
    pts = xy.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    t = np.linspace(0.0, 1.0, len(segs))
    lc = LineCollection(
        segs, array=t, cmap='rainbow', linewidth=1.7, rasterized=True, capstyle='round',
    )
    ax.add_collection(lc)


def plot_dataset(env, properties):
    device = DEVICE
    models = models_for(env)
    columns = expand_properties(properties)
    n_cols = len(columns)
    n_models = len(models)

    ds = registry_create_dataset(
        dataset_type=env,
        img_size=IMG_SIZE,
        episode_length=1,
        size=1,
        seed=0,
    )
    base_state = sample_base_state(ds.state_dim, ENV_SEEDS[env])
    print(f'[{env}] base state seed={ENV_SEEDS[env]} state={base_state.tolist()}')
    orig = ds.draw_states(base_state.unsqueeze(0)).clamp(0.0, 1.0)[0]
    orig_hwc = orig.permute(1, 2, 0).numpy()

    sweeps = []
    for title, dim in columns:
        states = sweep_states(base_state, dim)
        images = ds.draw_states(states).clamp(0.0, 1.0).cpu()
        var_hwc = images.permute(0, 2, 3, 1).numpy()
        thumb = highlight_from_sweep(orig_hwc, var_hwc)
        sweeps.append((title, images, thumb))

    xy_by_cell = {}
    for model_name, model_path in models:
        print(f'[{env}] Encoding {model_name} from {model_path} on {device}...')
        model, _cfg = load_pretrained_model(model_path / 'pre_train')
        model = model.to(device).eval()
        for col, (_title, images, _thumb) in enumerate(sweeps):
            emb = encode_images(model, images, device)
            xy_by_cell[(model_name, col)] = pca_xy(emb)
        del model
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()

    cell = CELL * FIG_SCALE
    fig = plt.figure(figsize=(cell * n_cols, cell * (n_models + 1) + 0.45))
    gs = fig.add_gridspec(
        n_models + 1,
        n_cols,
        height_ratios=[1.0] * (n_models + 1),
        hspace=0.14,
        wspace=0.12,
    )
    tick = int(XYLIM[1])
    ax_imgs = []
    ax_plots = [[] for _ in range(n_cols)]

    for col, (title, _images, thumb) in enumerate(sweeps):
        ax_img = fig.add_subplot(gs[0, col])
        ax_img.imshow(thumb, interpolation='nearest', aspect='auto')
        ax_img.set_title(title, fontsize=11)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_visible(False)
        ax_imgs.append(ax_img)

        for row, (model_name, _) in enumerate(models):
            ax = fig.add_subplot(gs[row + 1, col])
            rainbow_line(ax, xy_by_cell[(model_name, col)])
            ax.set_xlim(*XYLIM)
            ax.set_ylim(*XYLIM)
            ax.set_xticks([-tick, 0, tick])
            ax.set_yticks([-tick, 0, tick])
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelleft=(col == 0), labelbottom=(row == n_models - 1))
            if col == 0:
                ax.set_ylabel(model_name, fontsize=11)
            ax_plots[col].append(ax)

    fig.canvas.draw()
    for col, ax_img in enumerate(ax_imgs):
        ip = ax_img.get_position()
        for ax in ax_plots[col]:
            p = ax.get_position()
            ax.set_position([ip.x0, p.y1 - ip.height, ip.width, ip.height])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{env}.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out}')


def plot():
    for env, properties in DATASETS:
        plot_dataset(env, properties)


if __name__ == '__main__':
    plot()
