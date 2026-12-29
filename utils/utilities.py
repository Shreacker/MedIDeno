import csv
import json
import platform
import subprocess
import sys
import math
import random
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

from data_utils.ChestLDCT import WIN_MAX, WIN_MIN
from torch.optim.lr_scheduler import LambdaLR

log = logging.getLogger(__name__)
TISSUES = {'lung': (-950.0, -500.0), 'soft': (-150.0, 250.0), 'bone': (300.0, 1000.0)}
WINDOWS = {'lung': (-1350.0, 150.0), 'soft tissue': (-160.0, 240.0)}
MIN_TISSUE_PX = 100
EDGE_HU_PER_PX = 30.0

def str_to_bool(val):
    if isinstance(val, bool):
        return val
    val = str(val).lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return True
    if val in ('n', 'no', 'f', 'false', 'off', '0'):
        return False
    raise ValueError(f'Invalid truth value {val}.')

class TqdmHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            from tqdm.auto import tqdm
            tqdm.write(self.format(record), file=sys.stdout)
        except Exception:
            self.handleError(record)

def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s', '%Y-%m-%d %H:%M:%S')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    for h in (TqdmHandler(), logging.FileHandler(run_dir / 'train.log', encoding='utf-8')):
        h.setFormatter(fmt)
        root.addHandler(h)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_rng_state() -> dict:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (name, keys.tolist(), pos, has_gauss, cached),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }

def set_rng_state(state: dict | None) -> None:
    if not state:
        log.warning('checkpoint has no RNG states, continuing from the initial seed')
        return
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state['torch'].cpu())

    saved, current = len(state['cuda']), torch.cuda.device_count()
    for i in range(min(saved, current)):
        torch.cuda.set_rng_state(state['cuda'][i].cpu(), i)
    log.info('RNG restored: CPU + %d GPU (checkpoint had %d, this machine has %d)',
             min(saved, current), saved, current)

def select_gpus(device: torch.device, n_gpus: int | None) -> list[int]:
    if n_gpus is not None and n_gpus < 1:
        raise ValueError(f'--n_gpus must be >= 1, got {n_gpus}')
    if device.type != 'cuda':
        return []
    if device.index is not None:
        return [device.index]
    available = torch.cuda.device_count()
    if n_gpus is not None and n_gpus > available:
        log.warning('--n_gpus %d requested but only %d available', n_gpus, available)
    return list(range(min(n_gpus or available, available)))

def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (x*m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1.0)

def masked_loss(pred, tgt, mask, kind: str) -> torch.Tensor:
    d = pred - tgt
    return masked_mean(d.abs() if kind == 'l1' else d.pow(2), mask).mean()

def gaussian_window(size: int=11, sigma: float=1.5, device=None) -> torch.Tensor:
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-g**2 / (2*sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]

def ssim_map(x, y, w, c1: float=0.01**2, c2: float=0.03**2) -> torch.Tensor:
    p = w.shape[-1] // 2
    f = lambda t: F.conv2d(F.pad(t, (p, p, p, p), mode='reflect'), w)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x*x) - mx**2, f(y*y) - my**2, f(x*y) - mx*my
    return ((2*mx*my + c1)*(2*sxy + c2)) / ((mx**2 + my**2 + c1)*(sxx + syy + c2))

def image_metrics(pred, tgt, mask, w) -> dict:
    pred = pred.clamp(0, 1)
    mse = masked_mean((pred - tgt)**2, mask).clamp_min(1e-12)
    return {
        'psnr': 10*torch.log10(1.0 / mse),
        'ssim': masked_mean(ssim_map(pred, tgt, w), mask),
        'rmse_hu': mse.sqrt() * (WIN_MAX - WIN_MIN),
    }

def sharpness(pred, tgt, mask, w) -> torch.Tensor:
    def grad(t):
        return ((t[..., 1:-1, 2:] - t[..., 1:-1, :-2]) / 2, (t[..., 2:, 1:-1] - t[..., :-2, 1:-1]) / 2)

    p = w.shape[-1] // 2
    sx, sy = grad(F.conv2d(F.pad(tgt, (p, p, p, p), mode='reflect'), w))
    mag = torch.sqrt(sx**2 + sy**2)
    edge = mask[..., 1:-1, 1:-1] * (mag > EDGE_HU_PER_PX / (WIN_MAX - WIN_MIN))
    nx, ny = sx / mag.clamp_min(1e-8), sy / mag.clamp_min(1e-8)
    (px, py), (tx, ty) = grad(pred), grad(tgt)
    num = ((px*nx + py*ny) * edge).flatten(1).sum(1)
    den = ((tx*nx + ty*ny) * edge).flatten(1).sum(1)
    return torch.where(edge.flatten(1).sum(1) >= MIN_TISSUE_PX, num / den, torch.nan)

def detail_metrics(pred, tgt, mask, w) -> dict:
    pred = pred.clamp(0, 1)
    err = (pred - tgt) * (WIN_MAX - WIN_MIN)
    tgt_hu = tgt * (WIN_MAX - WIN_MIN) + WIN_MIN
    out = {'bias_hu': masked_mean(err, mask), 'sharpness': sharpness(pred, tgt, mask, w)}
    for name, (lo, hi) in TISSUES.items():
        region = mask * (tgt_hu >= lo) * (tgt_hu <= hi)
        ok = region.flatten(1).sum(1) >= MIN_TISSUE_PX
        out[f'rmse_{name}_hu'] = torch.where(ok, masked_mean(err**2, region).sqrt(), torch.nan)
        out[f'bias_{name}_hu'] = torch.where(ok, masked_mean(err, region), torch.nan)
    return out

def save_test_tables(rows: list[dict], run_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / 'test_per_slice.csv', index=False)
    groups = df.drop(columns='slice_idx').groupby('patient_id')
    patients = groups.mean()
    patients.insert(0, 'n_slices', groups.size())
    patients.to_csv(run_dir / 'test_per_patient.csv')
    return patients

def save_slice_png(path: Path, low, pred, full, title: str) -> None:
    from matplotlib.figure import Figure
    low, pred, full = (t.squeeze().float().cpu().clamp(0, 1).numpy() * (WIN_MAX - WIN_MIN) + WIN_MIN
                       for t in (low, pred, full))
    fig = Figure(figsize=(17, 8.5), layout='constrained')
    axes = fig.subplots(2, 4)
    errors = (('denoised - full dose', pred - full), ('low dose - full dose', low - full))
    for ax_row, (win, (lo, hi)), (err_name, err) in zip(axes, WINDOWS.items(), errors):
        for ax, (name, img) in zip(ax_row, (('low dose', low), ('denoised', pred), ('full dose', full))):
            ax.imshow(img, cmap='gray', vmin=lo, vmax=hi)
            ax.set_title(f'{name} ({win} window)')
        im = ax_row[3].imshow(err, cmap='RdBu_r', vmin=-200, vmax=200)
        ax_row[3].set_title(err_name)
        fig.colorbar(im, ax=ax_row[3], label='HU', shrink=0.8)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(title)
    fig.savefig(path, dpi=130)

def log_launch(run_dir: Path, mode: str, args, config: dict, gpus: list[int]) -> None:
    try:
        commit = subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=40', '--exclude=*'],
                                cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
                                check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    entry = {
        'time': datetime.now().isoformat(timespec='seconds'),
        'mode': mode,
        'git_commit': commit,
        'platform': platform.platform(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpus': [torch.cuda.get_device_name(i) for i in gpus],
        'args': vars(args),
        'config': config,
    }
    with (run_dir / 'launches.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')

def check_split(cache_dir: Path, run_dir: Path) -> None:
    saved = run_dir / 'splits.json'
    if not saved.exists():
        return
    old, new = json.loads(saved.read_text()), json.loads((Path(cache_dir) / 'splits.json').read_text())
    if any(sorted(old[k]) != sorted(new[k]) for k in ('train', 'val', 'test')):
        raise ValueError(f"{Path(cache_dir) / 'splits.json'} differs from the split this run was trained with "
                         f'({saved}); copy the run split over the cache split')

def prepare_metrics_csv(path: Path, fields: list[str], start: int, resume: bool) -> None:
    rows = []
    if path.exists():
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if rows and not resume:
            backup = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d-%H%M%S')}{path.suffix}")
            path.rename(backup)
            log.warning('starting fresh, previous metrics moved to %s', backup)
            rows = []
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields, restval='', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(r for r in rows if int(r['epoch']) < start)

def restore_stale(ck: dict, best_path: Path, val_every: int) -> int:
    if 'stale' in ck:
        return ck['stale']
    if not best_path.exists():
        return 0
    best_ck = torch.load(best_path, map_location='cpu', weights_only=False)
    if best_ck['best_psnr'] != ck['best_psnr']:
        log.warning('%s does not match the resumed checkpoint, early stopping count starts at 0', best_path)
        return 0
    return ck['epoch'] // val_every - best_ck['epoch'] // val_every

def save_ckpt(path: Path, model, opt, sched, scaler, epoch: int, best: float, stale: int, args, metrics: dict,
              extra: dict | None=None) -> None:
    torch.save({
        'model': model.state_dict(),
        'opt': opt.state_dict(),
        'sched': sched.state_dict(),
        'scaler': scaler.state_dict(),
        'rng': get_rng_state(),
        'epoch': epoch,
        'best_psnr': best,
        'stale': stale,
        'args': vars(args),
        'metrics': metrics,
        **(extra or {}),
    }, path)

def get_model(m_args: dict, device, n_slices: int | None=None) -> torch.nn.Module:
    from models.resunet import ResUNetDenoiser
    from models.iqa import MultiHeadIQA
    models = {'resunet': ResUNetDenoiser, 'iqa': MultiHeadIQA}

    arch = m_args['architecture']
    if arch.lower() not in models:
        raise ValueError(f'unknown model {arch}, choose from {list(models)}')
    if n_slices is not None:
        m_args = {**m_args, 'n_slices': n_slices}
    model = models[arch](d_args=m_args).to(device)
    nb_params = sum(p.numel() for p in model.parameters())
    print(f'No. model params: {nb_params}')
    
    return model

def create_optimizer(model: torch.nn.Module, o_args: dict, epochs: int, warmup_epochs: int, steps_per_epoch: int):
    optimizers = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam}
    name = o_args.get('optimizer', 'AdamW').lower()
    if name not in optimizers:
        raise ValueError(f"unknown optimizer {o_args['optimizer']}, choose from {list(optimizers)}")
    base_lr = o_args['base_lr']
    opt = optimizers[name](model.parameters(), lr=base_lr, weight_decay=o_args.get('weight_decay', 0.0))

    total = epochs * steps_per_epoch
    warm = warmup_epochs * steps_per_epoch
    floor = o_args.get('lr_min', 0.0) / base_lr
    sched = LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                     else floor + (1 - floor)*0.5*(1 + math.cos(math.pi*(s - warm) / max(1, total - warm))))
    
    return opt, sched