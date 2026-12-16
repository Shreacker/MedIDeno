import math

import torch
import torch.nn.functional as F

def _t(v, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(v, dtype=ref.dtype, device=ref.device)

def _pad(x: torch.Tensor, p: int) -> torch.Tensor:
    return F.pad(x, (p, p, p, p), mode='reflect') if p > 0 else x

def _win(xp: torch.Tensor, r: int, dy: int, dx: int, H: int, W: int) -> torch.Tensor:
    return xp[..., r + dy:r + dy + H, r + dx:r + dx + W]

def _finish(q: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    q = q.clamp(0, 1)

    return q if mask is None else torch.where(mask > 0, q, x)

def box(x: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return x
    
    return F.avg_pool2d(_pad(x, r), 2 * r + 1, stride=1)

def gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)

    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

def _grad(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = F.pad(u[..., :, 1:] - u[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(u[..., 1:, :] - u[..., :-1, :], (0, 0, 0, 1))

    return gx, gy

def _div(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    dx = torch.cat([px[..., :, :1], px[..., :, 1:-1] - px[..., :, :-2], -px[..., :, -2:-1]], dim=-1)
    dy = torch.cat([py[..., :1, :], py[..., 1:-1, :] - py[..., :-2, :], -py[..., -2:-1, :]], dim=-2)

    return dx + dy

def noise_map(x: torch.Tensor, g: torch.Tensor, r: int=7, floor: float=1e-3) -> torch.Tensor:
    d = x - g
    var = (box(d * d, r) - box(d, r) ** 2).clamp_min(0)
    k = 2 * r + 1
    var = F.max_pool2d(_pad(-F.max_pool2d(_pad(-var, r), k, stride=1), r), k, stride=1)

    return box(var, r).sqrt().clamp_min(floor)

def identity(x, g, sigma, mask=None):
    return x

def blend(x, g, sigma, mask=None, alpha=0.5):
    a = _t(alpha, x)

    return _finish((1 - a) * x + a * g, x, mask)

def usgf(x, g, sigma, mask=None, r=3, k=1.0, alpha=0.0):
    eps = (_t(k, x) * sigma) ** 2
    mx, mg = box(x, r), box(g, r)
    a = (box(x * g, r) - mx * mg) / ((box(g * g, r) - mg * mg).clamp_min(0) + eps)
    q = mx + a * (g - mg)
    q = q + _t(alpha, x) * (x - q)

    return _finish(q, x, mask)

def jbf(x, g, sigma, mask=None, r=3, sigma_s=2.0, k_r=1.0, nbr=None, sigma_z=1.0):
    ss2 = 2 * _t(sigma_s, x) ** 2
    sr2 = 2 * (_t(k_r, x) * sigma) ** 2
    H, W = x.shape[-2:]
    planes = [(x, g, 0.0)]
    if nbr is not None:
        planes += [(xs, gs, 1.0 / (2 * sigma_z ** 2)) for xs, gs in nbr]
    num, den = torch.zeros_like(x), torch.zeros_like(x)
    for xs, gs, wz in planes:
        xp, gp = _pad(xs, r), _pad(gs, r)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                gw = _win(gp, r, dy, dx, H, W)
                w = torch.exp(-wz - (dy * dy + dx * dx) / ss2 - (gw - g) ** 2 / sr2)
                num = num + w * _win(xp, r, dy, dx, H, W)
                den = den + w

    return _finish(num / den, x, mask)

def nlm(x, g, sigma, mask=None, search=10, patch=3, k_h=0.35, k_bias=0.0):
    h2 = (_t(k_h, x) * sigma) ** 2
    b = 2 * (_t(k_bias, x) * sigma) ** 2
    H, W = x.shape[-2:]
    xp, gp = _pad(x, search), _pad(g, search)
    num, den = torch.zeros_like(x), torch.zeros_like(x)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            d = box((g - _win(gp, search, dy, dx, H, W)) ** 2, patch)
            w = torch.exp(-(d - b).clamp_min(0) / h2)
            num = num + w * _win(xp, search, dy, dx, H, W)
            den = den + w

    return _finish(num / den, x, mask)

def tv(x, g, sigma, mask=None, k=1.5, n_iter=30):
    lam = 1.0 / (_t(k, x) * sigma)
    tau = s = 1.0 / math.sqrt(8.0)
    u, ub = x.clone(), x.clone()
    px, py = torch.zeros_like(x), torch.zeros_like(x)
    for _ in range(n_iter):
        gx, gy = _grad(ub)
        px, py = px + s * gx, py + s * gy
        n = torch.sqrt(px * px + py * py).clamp_min(1.0)
        px, py = px / n, py / n
        un = (u + tau * _div(px, py) + tau * lam * x) / (1 + tau * lam)
        ub, u = 2 * un - u, un

    return _finish(u, x, mask)

WAVELETS = {
    'haar': [0.7071067811865476, 0.7071067811865476],
    'db4': [-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
            -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523],
    'sym4': [-0.07576571478927333, -0.02963552764599851, 0.49761866763201545, 0.8037387518059161,
             0.29785779560527736, -0.09921954357684722, -0.012603967262037833, 0.0322231006040427],
}

def _bank(name: str) -> tuple[list[float], list[float]]:
    h = WAVELETS[name]
    L = len(h)

    return h, [(-1) ** k * h[L - 1 - k] for k in range(L)]

def _a1(x, h, f, d, dim):
    lo, hi = torch.zeros_like(x), torch.zeros_like(x)
    for k in range(len(h)):
        s = torch.roll(x, -d * k, dim)
        lo, hi = lo + h[k] * s, hi + f[k] * s

    return lo, hi

def _s1(lo, hi, h, f, d, dim):
    out = torch.zeros_like(lo)
    for k in range(len(h)):
        out = out + torch.roll(h[k] * lo + f[k] * hi, d * k, dim)

    return 0.5 * out

def swt2(x: torch.Tensor, levels: int, wname: str='db4'):
    h, f = _bank(wname)
    ll, details = x, []
    for j in range(levels):
        d = 2 ** j
        lo, hi = _a1(ll, h, f, d, -1)
        ll, lh = _a1(lo, h, f, d, -2)
        hl, hh = _a1(hi, h, f, d, -2)
        details.append((lh, hl, hh))

    return ll, details

def iswt2(ll: torch.Tensor, details, wname: str='db4') -> torch.Tensor:
    h, f = _bank(wname)
    for j in reversed(range(len(details))):
        d = 2 ** j
        lh, hl, hh = details[j]
        ll = _s1(_s1(ll, lh, h, f, d, -2), _s1(hl, hh, h, f, d, -2), h, f, d, -1)

    return ll

def _masked_median(v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is not None:
        v = torch.where(mask > 0, v, torch.full_like(v, float('nan')))

    return v.flatten(1).nanmedian(dim=1).values.view(-1, 1, 1, 1)

def wavelet(x, g, sigma, mask=None, levels=3, k=1.0, r=3, wname='db4', rule='bayes'):
    ll, details = swt2(x, levels, wname)
    rel = sigma / _masked_median(sigma, mask)
    n = x.shape[-1] * x.shape[-2] if mask is None else mask.flatten(1).sum(1).view(-1, 1, 1, 1)
    out = []
    for bands in details:
        nb = []
        for w in bands:
            sb = _masked_median(w.abs(), mask) / 0.6745 * rel
            if rule == 'visu':
                t = _t(k, x) * sb * torch.sqrt(2 * torch.log(_t(n, x)))
            else:
                sx = (box(w * w, r) - sb * sb).clamp_min(1e-12).sqrt()
                t = _t(k, x) * sb * sb / sx
            nb.append(torch.sign(w) * (w.abs() - t).clamp_min(0))
        out.append(tuple(nb))

    return _finish(iswt2(ll, out, wname), x, mask)

def z_blend(x, g, sigma, mask=None, nbr=None, w=0.25, k_t=2.0):
    (xm, gm), (xp, gp) = nbr
    w = _t(w, x).clamp(0, 1 / 3)
    t2 = (_t(k_t, x) * sigma) ** 2
    wm = w * torch.exp(-(g - gm) ** 2 / t2)
    wp = w * torch.exp(-(g - gp) ** 2 / t2)
    q = (1 - wm - wp) * x + wm * xm + wp * xp

    return _finish(q, x, mask)

def sharpen(x, g, sigma, mask=None, amount=0.5, blur=1.0, k_core=1.0, k_gate=3.0):
    r = x - gaussian(x, blur)
    t = _t(k_core, x) * sigma
    rc = torch.sign(r) * (r.abs() - t).clamp_min(0)
    gx, gy = _grad(gaussian(g, 1.0))
    m2 = gx * gx + gy * gy
    gate = m2 / (m2 + (_t(k_gate, x) * sigma) ** 2)

    return _finish(x + _t(amount, x) * gate * rc, x, mask)

OPERATORS = {
    'identity': identity,
    'blend': blend,
    'usgf': usgf,
    'jbf': jbf,
    'nlm': nlm,
    'tv': tv,
    'wavelet': wavelet,
    'z_blend': z_blend,
    'sharpen': sharpen,
}
