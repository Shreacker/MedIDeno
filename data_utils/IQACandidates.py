import hashlib
import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm.auto import tqdm

log = logging.getLogger(__name__)

PACK_SCALE = 65535.0
EST_SLICE_BYTES = 16 * 400 * 400 * 2
DISK_HEADROOM = 0.9

def file_sha1(path: str | Path, chunk: int=1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)

    return h.hexdigest()

def candidate_key(settings: dict) -> str:
    return hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]

def select_slices(dataset, stride: int, z_margin: int) -> list[int]:
    n_z = {}
    for p, z in dataset.index:
        n_z[p] = max(n_z.get(p, 0), z + 1)

    return [i for i, (p, z) in enumerate(dataset.index)
            if z_margin <= z < n_z[p] - z_margin and (z - z_margin) % stride == 0]

def body_bbox(body: np.ndarray, margin: int, min_size: int) -> tuple[int, int, int, int]:
    H, W = body.shape
    ys, xs = np.nonzero(body > 0.5)
    if len(ys) == 0:
        return 0, H, 0, W
    def fit(a, b, n):
        a, b = max(a, 0), min(b, n)
        if b - a < min_size:
            a = int(np.clip((a + b) // 2 - min_size // 2, 0, max(n - min_size, 0)))
            b = min(a + min_size, n)
        return int(a), int(b)
    y0, y1 = fit(ys.min() - margin, ys.max() + 1 + margin, H)
    x0, x1 = fit(xs.min() - margin, xs.max() + 1 + margin, W)

    return y0, y1, x0, x1

def check_disk(path: Path, n_slices: int, stride: int) -> None:
    need, free = n_slices * EST_SLICE_BYTES, shutil.disk_usage(path).free
    log.info('%s: %d slices to build, about %.1f GB (%.1f GB free)', path, n_slices, need / 1e9, free / 1e9)
    if need > DISK_HEADROOM * free:
        raise RuntimeError(f'{path} needs about {need / 1e9:.1f} GB for {n_slices} slices but only {free / 1e9:.1f} GB '
                           f'is free; raise the stride to about {math.ceil(stride * need / (DISK_HEADROOM * free))}')

@torch.no_grad()
def build_candidates(split: str, dataset, out_dir: Path, chains: dict, full_dose_key, generate, denoiser, scorer,
                     device, stride: int, z_margin: int, bbox_margin: int, min_size: int, batch_size: int=4,
                     num_workers: int=0, rebuild: bool=False) -> Path:
    split_dir, labels = out_dir / split, out_dir / f'labels_{split}.npz'
    split_dir.mkdir(parents=True, exist_ok=True)
    if labels.exists() and not rebuild:
        log.info('[%s] candidates already built: %s', split, labels)
        return labels
    idx = select_slices(dataset, stride, z_margin)
    names = [f'{dataset.pids[p]}_z{z:04d}' for p, z in (dataset.index[i] for i in idx)]
    todo = [i for i, n in zip(idx, names) if rebuild or not (split_dir / f'{n}.npz').exists()]
    log.info('[%s] %d slices selected (stride %d), %d to build', split, len(idx), stride, len(todo))
    check_disk(split_dir, len(todo), stride)
    full_idx = [k for k, c in enumerate(chains.values()) if c == full_dose_key]

    loader = DataLoader(Subset(dataset, todo), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available())
    cand_names = list(chains)
    for b in tqdm(loader, desc=f'[{split}] candidates', unit='batch', dynamic_ncols=True):
        ctx = b['input'].to(device, non_blocking=True).float()
        y = b['target'].to(device, non_blocking=True).float()
        mask = b['mask'].to(device, non_blocking=True).float()
        body = b['body'].to(device, non_blocking=True).float()
        cands, cand_names = generate(ctx, y, mask, denoiser, chains)
        for i, (pid, z) in enumerate(zip(b['patient_id'], b['slice_idx'].tolist())):
            s = scorer(cands[i][:, None], y[i:i + 1], body[i:i + 1])
            s[full_idx] = 1.0
            y0, y1, x0, x1 = body_bbox(body[i, 0].cpu().numpy(), bbox_margin, min_size)
            packed = torch.cat([cands[i], body[i]], dim=0)[:, y0:y1, x0:x1]
            packed = (packed.clamp(0, 1) * PACK_SCALE).round().to(torch.int32).cpu().numpy().astype(np.uint16)
            np.savez(split_dir / f'{pid}_z{z:04d}.npz', packed=packed, scores=s.float().cpu().numpy(),
                     bbox=np.array([y0, y1, x0, x1]))

    scores = np.stack([np.load(split_dir / f'{n}.npz')['scores'] for n in names])
    np.savez(labels, names=np.array(names), scores=scores, candidates=np.array(cand_names))
    log.info('[%s] %d slices -> %s', split, len(names), labels)

    return labels

class SliceCandidateDataset(Dataset):
    def __init__(self, cand_dir: str | Path, split: str, crop_size: int | None=None, augment: bool=False):
        d = np.load(Path(cand_dir) / f'labels_{split}.npz')
        self.split_dir = Path(cand_dir) / split
        self.names = d['names'].tolist()
        self.candidates = d['candidates'].tolist()
        self.scores = torch.from_numpy(d['scores']).float()
        self.crop_size, self.augment = crop_size, augment

    def __len__(self):
        return len(self.names)

    def _crop(self, packed: np.ndarray) -> np.ndarray:
        cs = self.crop_size
        _, H, W = packed.shape
        if cs is None or (H <= cs and W <= cs):
            return packed
        ys, xs = np.nonzero(packed[-1] > 0.5)
        if len(ys):
            j = torch.randint(len(ys), (1,)).item()
            cy, cx = int(ys[j]), int(xs[j])
        else:
            cy, cx = H // 2, W // 2
        jy, jx = torch.randint(-32, 33, (2,)).tolist()
        y0 = int(np.clip(cy - cs // 2 + jy, 0, max(H - cs, 0)))
        x0 = int(np.clip(cx - cs // 2 + jx, 0, max(W - cs, 0)))

        return packed[:, y0:y0 + cs, x0:x0 + cs]

    def __getitem__(self, i):
        packed = self._crop(np.load(self.split_dir / f'{self.names[i]}.npz')['packed'].astype(np.float32) / PACK_SCALE)
        if self.augment:
            r = torch.randint(0, 2, (2,)).tolist()
            if r[0]:
                packed = packed[:, :, ::-1]
            if r[1]:
                packed = packed[:, ::-1, :]
            packed = np.rot90(packed, torch.randint(0, 4, (1,)).item(), (1, 2))
        packed = torch.from_numpy(np.ascontiguousarray(packed))
        cands, mask = packed[:-1], packed[-1:]

        return torch.stack([cands, mask.expand_as(cands)], dim=1), self.scores[i]

def pad_collate(batch):
    H, W = max(x.shape[-2] for x, _ in batch), max(x.shape[-1] for x, _ in batch)
    xs = [F.pad(x, (0, W - x.shape[-1], 0, H - x.shape[-2])) for x, _ in batch]

    return torch.stack(xs), torch.stack([y for _, y in batch])

def get_iqa_loader(cand_dir: str | Path, split: str, batch_size: int, num_workers: int, crop_size: int | None=None,
                   augment: bool=False) -> DataLoader:
    train = split == 'train'
    ds = SliceCandidateDataset(cand_dir, split, crop_size if train else None, augment and train)

    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
                      collate_fn=pad_collate)
