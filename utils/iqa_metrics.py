import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from utils.utilities import ssim_map, gaussian_window, masked_mean

METRIC_NAMES = ['m_SSIM', 'm_GMSD', 'm_FSIM', 'm_LPIPS']

def m_ssim(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return masked_mean(ssim_map(pred, target, w), mask).clamp(0.0, 1.0)

def m_gmsd(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = F.avg_pool2d(pred * mask, 2, 2)
    t = F.avg_pool2d(target * mask, 2, 2)
    m = (F.avg_pool2d(mask, 2, 2) > 0.5).float()
    hx = torch.tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3) / 3.0
    hy = hx.transpose(-1, -2)
    def mag(u):
        u = F.pad(u, (1, 1, 1, 1), mode='reflect')
        return torch.sqrt(F.conv2d(u, hx) ** 2 + F.conv2d(u, hy) ** 2 + 1e-12)
    mp, mt = mag(p), mag(t)
    c = 170.0 / 255.0 ** 2
    gms = (2.0 * mp * mt + c) / (mp ** 2 + mt ** 2 + c)
    mean = masked_mean(gms, m)
    gmsd = masked_mean((gms - mean.view(-1, 1, 1, 1)) ** 2, m).clamp_min(0.0).sqrt()

    return torch.exp(-gmsd).clamp(0.0, 1.0)

class FSIMMetric(nn.Module):
    def __init__(self, n_scales: int=4, n_orient: int=4, min_wavelength: float=6.0, mult: float=2.0,
                 sigma_onf: float=0.55):
        super().__init__()
        self.n_scales, self.n_orient = n_scales, n_orient
        self.min_wavelength, self.mult, self.sigma_onf = min_wavelength, mult, sigma_onf
        self._key, self._filters = None, None

    def _log_gabor(self, H: int, W: int, device) -> torch.Tensor:
        if self._key == (H, W, device):
            return self._filters
        fy = torch.fft.fftfreq(H, device=device)[:, None]
        fx = torch.fft.fftfreq(W, device=device)[None, :]
        radius = torch.sqrt(fx ** 2 + fy ** 2)
        radius[0, 0] = 1.0
        theta = torch.atan2(-fy, fx)
        lp = 1.0 / (1.0 + (radius / 0.45) ** 30)
        filters = []
        for o in range(self.n_orient):
            ang = o * math.pi / self.n_orient
            ds = torch.sin(theta) * math.cos(ang) - torch.cos(theta) * math.sin(ang)
            dc = torch.cos(theta) * math.cos(ang) + torch.sin(theta) * math.sin(ang)
            dtheta = torch.clamp(torch.abs(torch.atan2(ds, dc)) * self.n_orient / 2.0, max=math.pi)
            spread = (torch.cos(dtheta) + 1.0) / 2.0
            for s in range(self.n_scales):
                fo = 1.0 / (self.min_wavelength * self.mult ** s)
                lg = torch.exp(-(torch.log(radius / fo)) ** 2 / (2.0 * math.log(self.sigma_onf) ** 2)) * lp
                lg[0, 0] = 0.0
                filters.append(lg * spread)
        self._key, self._filters = (H, W, device), torch.stack(filters)

        return self._filters

    def _phase_congruency(self, img: torch.Tensor) -> torch.Tensor:
        B, _, H, W = img.shape
        resp = torch.fft.ifft2(torch.fft.fft2(img[:, 0])[:, None] * self._log_gabor(H, W, img.device)[None])
        even = resp.real.view(B, self.n_orient, self.n_scales, H, W)
        odd = resp.imag.view(B, self.n_orient, self.n_scales, H, W)
        an = torch.sqrt(even ** 2 + odd ** 2 + 1e-12)
        sum_e, sum_o = even.sum(2), odd.sum(2)
        sum_an = an.sum(2).clamp_min(1e-8)
        x_energy = torch.sqrt(sum_e ** 2 + sum_o ** 2 + 1e-12)
        mean_e, mean_o = (sum_e / x_energy)[:, :, None], (sum_o / x_energy)[:, :, None]
        energy = (even * mean_e + odd * mean_o - torch.abs(even * mean_o - odd * mean_e)).sum(2)
        tau = an[:, :, 0].median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values / 0.6745 * 1.5

        return (torch.relu(energy - tau) / sum_an).mean(1, keepdim=True)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        p, t = pred * mask, target * mask
        pc1, pc2 = self._phase_congruency(p), self._phase_congruency(t)
        sx = torch.tensor([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3) / 16.0
        sy = sx.transpose(-1, -2)
        def mag(u):
            u = F.pad(u, (1, 1, 1, 1), mode='reflect')
            return torch.sqrt(F.conv2d(u, sx) ** 2 + F.conv2d(u, sy) ** 2 + 1e-12)
        g1, g2 = mag(p), mag(t)
        T1, T2 = 0.85, 160.0 / 255.0 ** 2
        s_pc = (2.0 * pc1 * pc2 + T1) / (pc1 ** 2 + pc2 ** 2 + T1)
        s_g = (2.0 * g1 * g2 + T2) / (g1 ** 2 + g2 ** 2 + T2)
        pc_m = torch.maximum(pc1, pc2) * mask

        return ((s_pc * s_g * pc_m).flatten(1).sum(1) / pc_m.flatten(1).sum(1).clamp_min(1e-8)).clamp(0.0, 1.0)

class FourHeadScorer(nn.Module):
    def __init__(self, device, lpips_net: str='alex', weights_dir: str | Path | None=None):
        super().__init__()
        import lpips
        self.w = gaussian_window(device=device)
        self.fsim = FSIMMetric().to(device)
        prev = torch.hub.get_dir()
        if weights_dir is not None:
            Path(weights_dir).mkdir(parents=True, exist_ok=True)
            torch.hub.set_dir(str(weights_dir))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, module='torchvision.models._utils')
                self.lpips_fn = lpips.LPIPS(pretrained=False, net=lpips_net, verbose=False)
        finally:
            torch.hub.set_dir(prev)
        lin = Path(lpips.__file__).parent / 'weights' / 'v0.1' / f'{lpips_net}.pth'
        self.lpips_fn.load_state_dict(torch.load(lin, map_location='cpu', weights_only=False), strict=False)
        self.lpips_fn = self.lpips_fn.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, cands: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        M = cands.shape[0]
        t, m = target.expand(M, -1, -1, -1), mask.expand(M, -1, -1, -1)
        rgb = lambda u: ((u * m) * 2.0 - 1.0).repeat(1, 3, 1, 1)
        lp = self.lpips_fn(rgb(cands), rgb(t)).view(M)

        return torch.stack([m_ssim(cands, t, m, self.w), m_gmsd(cands, t, m), self.fsim(cands, t, m),
                            (1.0 - lp).clamp(0.0, 1.0)], dim=-1)

class IQARankingLoss(nn.Module):
    def __init__(self, huber_delta: float=0.05, lambda_rank: float=1.0, rank_margin: float | list[float]=0.0):
        super().__init__()
        self.huber_delta, self.lambda_rank = huber_delta, lambda_rank
        self.rank_margin = ([float(rank_margin)] if isinstance(rank_margin, (int, float))
                            else [float(m) for m in rank_margin])

    def forward(self, m_hat: torch.Tensor, m_tilde: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        huber, rank = 0.0, 0.0
        for k in range(m_hat.shape[-1]):
            pred, gt = m_hat[..., k], m_tilde[..., k]
            huber = huber + F.huber_loss(pred, gt, delta=self.huber_delta)
            d_gt = gt.unsqueeze(2) - gt.unsqueeze(1)
            d_pred = pred.unsqueeze(2) - pred.unsqueeze(1)
            margin = self.rank_margin[k] if k < len(self.rank_margin) else self.rank_margin[-1]
            valid = (d_gt > max(margin, 1e-6)).float()
            rank = rank + (F.relu(d_gt - d_pred) * valid).sum() / valid.sum().clamp_min(1.0)

        return huber + self.lambda_rank * rank, huber.detach(), rank.detach()

def pair_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    iu, ju = np.triu_indices(gt.shape[1], k=1)
    d_gt, d_pred = gt[:, iu] - gt[:, ju], pred[:, iu] - pred[:, ju]
    valid = np.abs(d_gt) > 1e-6

    return float((((d_gt > 0) == (d_pred > 0)) & valid).sum() / max(valid.sum(), 1))

def ranking_metrics(m_hat: np.ndarray, m_tilde: np.ndarray, hard_idx: list[int], base_idx: list[int]) -> dict:
    res = {}
    for k, name in enumerate(METRIC_NAMES):
        pred, gt = m_hat[:, :, k], m_tilde[:, :, k]
        rhos = [spearmanr(pred[s, hard_idx], gt[s, hard_idx]).statistic for s in range(len(gt))]
        res[f'{name}_mae'] = float(np.abs(pred - gt).mean())
        res[f'{name}_all_acc'] = pair_accuracy(pred, gt)
        res[f'{name}_hard_acc'] = pair_accuracy(pred[:, hard_idx], gt[:, hard_idx])
        res[f'{name}_base_acc'] = pair_accuracy(pred[:, base_idx], gt[:, base_idx])
        res[f'{name}_hard_spearman'] = float(np.nanmean(rhos)) if rhos else float('nan')
    for key in ('mae', 'all_acc', 'hard_acc', 'base_acc', 'hard_spearman'):
        res[f'mean_{key}'] = float(np.mean([res[f'{n}_{key}'] for n in METRIC_NAMES]))

    return res
