import base64
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from data_utils.ChestLDCT import FOV_HU, HU_MAX, HU_MIN, compute_body_mask, hu_to_unit
from data_utils.IQACandidates import PACK_SCALE, body_bbox
from policynet.actions import ACTION_IDS, N_ACTIONS, STOP
from policynet.env import MIN_BODY_PX, CTDenoiseEnv, RewardConfig, load_denoiser
from policynet.policy import PolicyNet
from utils.utilities import get_model

SIZE = 512
SCORES = ['SSIM', 'GMSD', 'FSIM', 'LPIPS']

def decode_slices(data: str, n_slices: int) -> np.ndarray:
    expected = n_slices * SIZE * SIZE * 2
    if not isinstance(data, str) or len(data) > 2 * expected:
        raise ValueError('The upload is too large.')
    try:
        unzip = zlib.decompressobj(31)
        raw = unzip.decompress(base64.b64decode(data, validate=True), expected + 1)
    except (ValueError, zlib.error) as e:
        raise ValueError('The upload could not be read.') from e
    if len(raw) != expected:
        raise ValueError(f'Expected {n_slices} slices of {SIZE} x {SIZE} pixels.')

    return np.frombuffer(raw, dtype='<i2').reshape(n_slices, SIZE, SIZE).clip(HU_MIN, HU_MAX)

def encode_image(x: np.ndarray) -> str:
    packed = (x.clip(0, 1) * PACK_SCALE).round().astype('<u2')
    gz = zlib.compressobj(6, zlib.DEFLATED, 31)

    return base64.b64encode(gz.compress(packed.tobytes()) + gz.flush()).decode()

class Engine:
    def __init__(self, assets: Path, device: str):
        self.config = json.loads((assets / 'config.json').read_text())
        self.device = torch.device(device)
        self.amp = self.device.type == 'cuda'
        self.n_slices = self.config['n_slices']
        self.max_steps = self.config['env_config']['max_steps']
        self.denoiser = load_denoiser(assets / 'denoiser.json', assets / 'denoiser.pt', self.device, self.amp)
        load = lambda name: torch.load(assets / name, map_location='cpu', weights_only=True)['model']
        self.policy = PolicyNet(self.make_env('cpu').obs_channels, N_ACTIONS, self.max_steps,
                                **self.config['policy_config'])
        self.policy.load_state_dict(load('policy.pt'))
        self.policy = self.policy.to(self.device).eval().requires_grad_(False)
        self.grader = get_model(self.config['grader']['model_config'], self.device)
        self.grader.load_state_dict(load('grader.pt'))
        self.grader = self.grader.eval().requires_grad_(False)

    def make_env(self, device=None) -> CTDenoiseEnv:
        reward = RewardConfig(**self.config['env_config']['reward'])

        return CTDenoiseEnv(self.denoiser, self.max_steps, reward, device=device or self.device)

    def make_batch(self, hu: np.ndarray, body: np.ndarray | None=None) -> dict:
        center = hu[self.n_slices // 2]
        mask = (center > FOV_HU).astype(np.float32)
        if mask.sum() < MIN_BODY_PX:
            raise ValueError('This slice is empty.')
        body = compute_body_mask(center) * mask if body is None else body
        x = hu_to_unit(hu.astype(np.float32)).astype(np.float32)
        tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None]

        return {'input': tensor(x), 'target': tensor(x[self.n_slices // 2][None]),
                'mask': tensor(mask[None]), 'body': tensor(body[None])}

    def grade(self, images: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        cfg = self.config['grader']
        y0, y1, x0, x1 = body_bbox(body[0, 0].cpu().numpy(), cfg['bbox_margin'], cfg['crop_size'])
        x = (images[..., y0:y1, x0:x1].clamp(0, 1) * PACK_SCALE).round() / PACK_SCALE
        m = body[..., y0:y1, x0:x1].expand_as(x)
        with torch.autocast(self.device.type, enabled=self.amp):
            p = self.grader(torch.cat([x, m], dim=1))

        return p.float()

    @torch.no_grad()
    def run(self, hu: np.ndarray, body: np.ndarray | None=None):
        batch, env, over, actions = self.make_batch(hu, body), self.make_env(), False, []
        yield {'type': 'start', 'device': self.device.type}
        obs = env.reset(batch)
        while not over:
            with torch.autocast(self.device.type, enabled=self.amp):
                logits, _ = self.policy(obs['image'], obs['history'])
            a = logits.float().argmax(-1)
            k = a.item()
            if k != STOP:
                yield {'type': 'step', 'index': len(actions), 'action': ACTION_IDS[k], 'state': 'running'}
            t0 = time.perf_counter()
            obs, _, _, over, _ = env.step(a)
            actions.append(ACTION_IDS[k])
            yield {'type': 'step', 'index': len(actions) - 1, 'action': ACTION_IDS[k], 'state': 'done',
                   'seconds': round(time.perf_counter() - t0, 3)}
        before, after = self.grade(torch.cat([env.x0, env.x]), env.rmask).cpu().tolist()
        yield {'type': 'result', 'actions': actions, 'before': dict(zip(SCORES, before)),
               'after': dict(zip(SCORES, after)), 'image': env.x[0, 0].float().cpu().numpy()}
