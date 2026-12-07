import sys
import math
import random
import logging
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from data_utils.ChestLDCT import WIN_MAX, WIN_MIN
from torch.optim.lr_scheduler import LambdaLR

log = logging.getLogger(__name__)

def str_to_bool(val):
    if isinstance(val, bool):
        return val
    val = str(val).lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return True
    if val in ('n', 'no', 'f', 'false', 'off', '0'):
        return False
    raise ValueError(f'Invalid truth value {val}.')

def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s', '%Y-%m-%d %H:%M:%S')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / 'train.log', encoding='utf-8')):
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

def save_ckpt(path: Path, model, opt, sched, scaler, epoch: int, best: float, args, metrics: dict) -> None:
    torch.save({
        'model': model.state_dict(),
        'opt': opt.state_dict(),
        'sched': sched.state_dict(),
        'scaler': scaler.state_dict(),
        'rng': get_rng_state(),
        'epoch': epoch,
        'best_psnr': best,
        'args': vars(args),
        'metrics': metrics,
    }, path)

def get_model(m_args: dict, device, n_slices: int | None=None) -> torch.nn.Module:
    from models.resunet import ResUNetDenoiser
    models = {'resunet': ResUNetDenoiser}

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