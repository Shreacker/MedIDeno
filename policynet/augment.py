import torch

from policynet.actions import ACTIONS, step, make_context

AUG_TOOLS = torch.tensor([k for k, (n, _) in enumerate(ACTIONS) if n not in ('stop', 'denoiser')])

@torch.no_grad()
def augment_centre(ctx: torch.Tensor, mask: torch.Tensor, p: float, max_tools: int=2, self_prob: float=0.0,
                   denoise=None, gen: torch.Generator | None=None) -> torch.Tensor:
    B, c = ctx.shape[0], ctx.shape[1] // 2
    sel = (torch.rand(B, generator=gen) < p).nonzero().view(-1)
    if len(sel) == 0:
        return ctx
    dev = ctx.device
    idx = sel.to(dev)
    cs, ms = ctx[idx], mask[idx]
    xs = cs[:, c:c + 1].clone()
    n = len(sel)

    if denoise is not None and self_prob > 0:
        use = torch.rand(n, generator=gen) < self_prob
        if use.any():
            alpha = torch.where(torch.rand(n, generator=gen) < 0.5, 0.5, 1.0).view(-1, 1, 1, 1).to(dev)
            u = use.nonzero().view(-1).to(dev)
            y = denoise(cs[u]).float().clamp(0, 1)
            xs[u] = torch.where(ms[u] > 0, (1 - alpha[u]) * xs[u] + alpha[u] * y, xs[u])

    n_tools = torch.randint(1, max_tools + 1, (n,), generator=gen)
    cx = make_context(cs, ms)
    for j in range(max_tools):
        a = AUG_TOOLS[torch.randint(len(AUG_TOOLS), (n,), generator=gen)]
        done = (n_tools <= j).to(dev)
        xs, _ = step(xs, cx, a.to(dev), done=done)

    out = ctx.clone()
    out[idx, c:c + 1] = xs

    return out
