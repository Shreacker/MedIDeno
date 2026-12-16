###
import torch

from policynet.actions import ACTION_IDS, make_context, step

FULL_DOSE = 'full_dose'
CHAINS = {
    '00_low_dose': [],
    '01_full_dose': FULL_DOSE,
    '02_base_denoiser': ['den'],
    '03_usgf_strong': ['usgf_strong'],
    '04_usgf_mild': ['usgf_mild'],
    '05_jbf_light': ['jbf_light'],
    '06_jbf_strong': ['jbf_strong'],
    '07_tv': ['tv'],
    '08_wavelet': ['wavelet'],
    '09_base_usgf': ['den', 'usgf_strong'],
    '10_base_jbf_light': ['den', 'jbf_light'],
    '11_jbf_strong_sharpen': ['jbf_strong', 'sharpen'],
    '12_base_usgf_sharpen': ['den', 'usgf_strong', 'sharpen'],
    '13_base_usgf_jbf_light': ['den', 'usgf_strong', 'jbf_light'],
    '14_base_usgf_zblend_sharpen': ['den', 'usgf_strong', 'zblend_strong', 'sharpen'],
}

def action_index(action_id: str) -> int:
    return ACTION_IDS.index(action_id)

@torch.no_grad()
def apply_chain(chain: list[str], x: torch.Tensor, cx, model=None) -> torch.Tensor:
    for action_id in chain:
        x, _ = step(x, cx, torch.full((x.shape[0],), action_index(action_id), device=x.device), model=model)

    return x

@torch.no_grad()
def generate_candidates(ctx: torch.Tensor, target: torch.Tensor | None, mask: torch.Tensor, model=None,
                        chains: dict | None=None) -> tuple[torch.Tensor, list[str]]:
    chains = CHAINS if chains is None else chains
    cx = make_context(ctx, mask, model)
    c = cx.ctx.shape[1] // 2
    cache = {(): cx.ctx[:, c:c + 1]}
    outs, names = [], []
    for name, chain in chains.items():
        if chain == FULL_DOSE:
            if target is None:
                continue
            outs.append(target)
            names.append(name)
            continue
        key = ()
        for action_id in chain:
            prev, key = key, key + (action_id,)
            if key not in cache:
                cache[key] = apply_chain([action_id], cache[prev], cx, model)
        outs.append(cache[key])
        names.append(name)

    return torch.cat(outs, dim=1), names
