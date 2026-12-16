import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from policynet.actions import step as apply_actions, estimate_sigma, guide, make_context, N_ACTIONS, STOP, DEN_SLICES
from utils.utilities import ssim_map, gaussian_window, masked_mean, get_model

SIGMA_OBS_SCALE = 2000.0 / 40.0
MIN_BODY_PX = 256
PREWITT =torch.tensor([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]) / 3.0

@dataclass
class RewardConfig:
    w_mse: float = 1.0
    w_ssim: float = 1.0
    w_gms: float = 1.0
    gms_c: float = 0.0026
    step_cost: float = 0.0
    w_grader: float = 0.0

class FrozenDenoiser(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, amp: bool=True):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.amp = amp

    @torch.no_grad()
    def forward(self, x):
        dev = x.device.type
        with torch.autocast(dev, enabled=self.amp and dev == 'cuda'):
            return self.model(x).float()

def load_denoiser(config_path: str, ckpt_path: str, device, amp: bool=True) -> FrozenDenoiser:
    config = json.loads(open(config_path).read())
    model = get_model(config['model_config'], device, n_slices=config['n_slices'])
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck)

    return FrozenDenoiser(model, amp)

def gms_map(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    k = PREWITT.to(x)
    kx, ky = k.view(1, 1, 3, 3), k.t().contiguous().view(1, 1, 3, 3)
    def mag(t):
        t = F.pad(t, (1, 1, 1, 1), mode='reflect')
        return torch.sqrt(F.conv2d(t, kx) ** 2 + F.conv2d(t, ky) ** 2)
    mx, my = mag(x), mag(y)

    return (2 * mx * my + c) / (mx * mx + my * my + c)

class CTDenoiseEnv:
    def __init__(self, model=None, max_steps: int=5, reward: RewardConfig | None=None, grader=None, device=None):
        self.model, self.max_steps, self.grader = model, max_steps, grader
        self.cfg = reward or RewardConfig()
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.w = gaussian_window(device=self.device)
        self.n_actions = N_ACTIONS
        self.pad_action = N_ACTIONS

    @property
    def obs_channels(self) -> int:
        return DEN_SLICES + 3

    def _quality(self, x: torch.Tensor) -> dict:
        m = self.rmask
        q = {'mse': masked_mean((x - self.y) ** 2, m)}
        if self.cfg.w_ssim:
            q['ssim'] = masked_mean(ssim_map(x, self.y, self.w), m)
        if self.cfg.w_gms:
            q['gms'] = masked_mean(gms_map(x, self.y, self.cfg.gms_c), m)
        if self.cfg.w_grader and self.grader is not None:
            s = self.grader(x)
            q['grader'] = s.view(-1) if s.dim() <= 2 else masked_mean(s, m)

        return q

    def observation(self) -> dict:
        t = torch.full_like(self.x, self.t / self.max_steps)

        return {
            'image': torch.cat([self.ctx, self.x, self.sigma * SIGMA_OBS_SCALE, t], dim=1),
            'history': self.history.clone(),
            'done': self.done.clone(),
        }

    @torch.no_grad()
    def reset(self, batch: dict) -> dict:
        full = batch['input'].to(self.device, non_blocking=True).float()
        self.y = batch['target'].to(self.device, non_blocking=True).float()
        self.mask = batch['mask'].to(self.device, non_blocking=True).float()
        self.rmask = self.mask
        if 'body' in batch:
            body = batch['body'].to(self.device, non_blocking=True).float()
            ok = body.flatten(1).sum(1) >= MIN_BODY_PX
            self.rmask = torch.where(ok.view(-1, 1, 1, 1), body, self.mask)
        self.cx = make_context(full, self.mask, self.model)
        self.ctx = self.cx.ctx
        B, c = self.ctx.shape[0], self.ctx.shape[1] // 2
        self.x0 = self.ctx[:, c:c + 1].clone()
        self.x = self.x0.clone()
        self.done = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.history = torch.full((B, self.max_steps), self.pad_action, dtype=torch.long, device=self.device)
        self.g = guide(self.x)
        self.sigma = estimate_sigma(self.x, self.g)
        self.q0 = self.q = self._quality(self.x)
        self.t = 0

        return self.observation()

    def _reward(self, q_new: dict, active: torch.Tensor) -> tuple[torch.Tensor, dict]:
        cfg, q = self.cfg, self.q
        parts = {'mse': cfg.w_mse * (q['mse'] - q_new['mse']) / self.q0['mse'].clamp_min(1e-12)}
        if 'ssim' in q_new:
            parts['ssim'] = cfg.w_ssim * (q_new['ssim'] - q['ssim'])
        if 'gms' in q_new:
            parts['gms'] = cfg.w_gms * (q_new['gms'] - q['gms'])
        if 'grader' in q_new:
            parts['grader'] = cfg.w_grader * (q_new['grader'] - q['grader'])
        if cfg.step_cost:
            parts['step'] = -cfg.step_cost * torch.ones_like(active)
        parts = {k: v * active for k, v in parts.items()}

        return sum(parts.values()), parts

    @torch.no_grad()
    def step(self, a: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, bool, dict]:
        a = a.to(self.device).view(-1).long()
        live = ~self.done
        active = (live & (a != STOP)).float()
        x_new, done_new = apply_actions(self.x, self.cx, a, self.done, self.model, self.g, self.sigma)
        q_new = self._quality(x_new)
        reward, parts = self._reward(q_new, active)
        self.history[live, self.t] = a[live]
        self.x, self.done, self.q, self.parts = x_new, done_new, q_new, parts
        self.g = guide(self.x)
        self.sigma = estimate_sigma(self.x, self.g)
        self.t += 1
        over = bool(self.done.all()) or self.t >= self.max_steps
        info = {f'r_{k}': v.mean().item() for k, v in parts.items()}
        info.update(self.metrics())
        info['action_hist'] = torch.bincount(a[live], minlength=N_ACTIONS).tolist()

        return self.observation(), reward, self.done, over, info

    def metrics(self) -> dict:
        mse = self.q['mse'].clamp_min(1e-12)
        ssim = self.q['ssim'] if 'ssim' in self.q else masked_mean(ssim_map(self.x, self.y, self.w), self.rmask)

        return {
            'psnr': (10 * torch.log10(1.0 / mse)).mean().item(),
            'ssim': ssim.mean().item(),
            'done_frac': self.done.float().mean().item(),
        }
