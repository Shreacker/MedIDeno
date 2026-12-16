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
    ('sharpen', dict(amount=0.5, blur=1.0)),
]
N_ACTIONS = len(ACTIONS)
ACTION_NAMES = [f'{n}' + ''.join(f'_{k}{v}' for k, v in kw.items()) for n, kw in ACTIONS]
GUIDE_SIGMA = 1.0
SIGMA_SCALE = 0.59
NBR_OPS = ('jbf', 'z_blend')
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

def apply_action(k: int, x, ctx, mask, model=None, nbr=None) -> torch.Tensor:
    name, kw = ACTIONS[k]
    if name == 'stop':
        return x
    if name == 'denoiser':
        assert model is not None, 'denoiser action needs a model'
        return torch.where(mask > 0, run_denoiser(model, x, ctx, **kw), x)
    g = guide(x)
    sigma = estimate_sigma(x, g)
    if name in NBR_OPS:
        return apply_op(name, x, g, sigma, mask, nbr=neighbors(ctx) if nbr is None else nbr, **kw)
    if name in SELF_GUIDED:
        return apply_op(name, x, x, sigma, mask, **kw)

    return apply_op(name, x, g, sigma, mask, **kw)

@torch.no_grad()
def step(x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor, a: torch.Tensor,
         done: torch.Tensor | None=None, model=None, nbr=None) -> tuple[torch.Tensor, torch.Tensor]:
    a = a.view(-1).long()
    done = torch.zeros_like(a, dtype=torch.bool) if done is None else done.view(-1)
    done = done | (a == STOP)
    out = x.clone()
    for k in a[~done].unique().tolist():
        idx = ((a == k) & ~done).nonzero().view(-1)
        sub_nbr = None if nbr is None else [(xs[idx], gs[idx]) for xs, gs in nbr]
        out[idx] = apply_action(k, x[idx], ctx[idx], mask[idx], model, sub_nbr)

    return out, done
