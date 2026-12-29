from dataclasses import dataclass

import torch

from policynet.operators import OPERATORS, noise_map, gaussian

STOP = 0
ACTIONS = [
    ('stop', {}),
    ('denoiser', dict(alpha=1.0)),
    ('denoiser', dict(alpha=0.5)),
    ('usgf', dict(r=4, k=1.5, alpha=0.3)),
    ('usgf', dict(r=2, k=2.0, alpha=0.7)),
    ('jbf', dict(r=2, sigma_s=1.5, k_r=0.5)),
    ('jbf', dict(r=3, sigma_s=2.5, k_r=1.0)),
    ('nlm', dict(search=7, patch=3, k_h=0.5)),
    ('tv', dict(k=1.0, n_iter=30)),
    ('wavelet', dict(levels=3, k=2.0, wname='db4', rule='bayes')),
    ('z_blend', dict(w=0.15, k_t=4.0)),
    ('z_blend', dict(w=0.3, k_t=4.0)),
    ('sharpen', dict(amount=1.0, blur=1.0, k_core=0.5, k_gate=1.0)),
]
N_ACTIONS = len(ACTIONS)
ACTION_IDS = ['stop', 'den', 'den_half', 'usgf_strong', 'usgf_mild', 'jbf_light', 'jbf_strong', 'nlm', 'tv',
              'wavelet', 'zblend_light', 'zblend_strong', 'sharpen']
ACTION_NAMES = [f'{n}' + ''.join(f'_{k}{v}' for k, v in kw.items()) for n, kw in ACTIONS]
GUIDE_SIGMA = 1.0
SIGMA_SCALE = 0.94
DEN_SLICES = 5
SELF_GUIDED = ('usgf',)

def apply_op(name: str, x, g, sigma, mask=None, **kw) -> torch.Tensor:
    return OPERATORS[name](x, g, sigma, mask, **kw)

def guide(x: torch.Tensor) -> torch.Tensor:
    return gaussian(x, GUIDE_SIGMA)

def estimate_sigma(x: torch.Tensor, g: torch.Tensor | None=None) -> torch.Tensor:
    return noise_map(x, guide(x) if g is None else g) / SIGMA_SCALE

def neighbors(ctx: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    c = ctx.shape[1] // 2
    out = []
    for z in (c - 1, c + 1):
        xs = ctx[:, z:z + 1]
        out.append((xs, guide(xs)))

    return out

def run_denoiser(model, x: torch.Tensor, ctx: torch.Tensor, alpha: float) -> torch.Tensor:
    c = ctx.shape[1] // 2
    inp = torch.cat([ctx[:, :c], x, ctx[:, c + 1:]], dim=1)
    y = model(inp).clamp(0, 1)

    return (1 - alpha) * x + alpha * y

@dataclass
class Context:
    ctx: torch.Tensor
    mask: torch.Tensor
    nbr: list
    zbr: list | None = None

    def index(self, idx: torch.Tensor) -> 'Context':
        sub = lambda pairs: None if pairs is None else [(a[idx], b[idx]) for a, b in pairs]

        return Context(self.ctx[idx], self.mask[idx], sub(self.nbr), sub(self.zbr))

@torch.no_grad()
def make_context(ctx: torch.Tensor, mask: torch.Tensor, model=None) -> Context:
    D, h = ctx.shape[1], DEN_SLICES // 2
    c = D // 2
    win = ctx[:, c - h:c + h + 1]
    zbr = None
    if model is not None and D >= DEN_SLICES + 2:
        zbr = []
        for s in (c - 1, c + 1):
            d = model(ctx[:, s - h:s + h + 1]).float().clamp(0, 1)
            d = torch.where(mask > 0, d, ctx[:, s:s + 1])
            zbr.append((d, guide(d)))

    return Context(win, mask, neighbors(win), zbr)

def apply_action(k: int, x: torch.Tensor, cx: Context, model=None, g=None, sigma=None) -> torch.Tensor:
    name, kw = ACTIONS[k]
    if name == 'stop':
        return x
    if name == 'denoiser':
        assert model is not None, 'denoiser action needs a model'
        return torch.where(cx.mask > 0, run_denoiser(model, x, cx.ctx, **kw), x)
    g = guide(x) if g is None else g
    sigma = estimate_sigma(x, g) if sigma is None else sigma
    if name == 'jbf':
        return apply_op(name, x, g, sigma, cx.mask, nbr=cx.nbr, **kw)
    if name == 'z_blend':
        return apply_op(name, x, g, sigma, cx.mask, nbr=cx.zbr or cx.nbr, **kw)
    if name in SELF_GUIDED:
        return apply_op(name, x, x, sigma, cx.mask, **kw)

    return apply_op(name, x, g, sigma, cx.mask, **kw)

@torch.no_grad()
def step(x: torch.Tensor, cx: Context, a: torch.Tensor, done: torch.Tensor | None=None, model=None,
         g: torch.Tensor | None=None, sigma: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor]:
    a = a.view(-1).long()
    done = torch.zeros_like(a, dtype=torch.bool) if done is None else done.view(-1)
    done = done | (a == STOP)
    out = x.clone()
    live = a[~done].unique().tolist()
    if any(ACTIONS[k][0] != 'denoiser' for k in live):
        g = guide(x) if g is None else g
        sigma = estimate_sigma(x, g) if sigma is None else sigma
    for k in live:
        idx = ((a == k) & ~done).nonzero().view(-1)
        sub = lambda t: None if t is None else t[idx]
        out[idx] = apply_action(k, x[idx], cx.index(idx), model, sub(g), sub(sigma))

    return out, done
