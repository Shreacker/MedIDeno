import os
import json
import re
import logging
from typing import Sequence, Optional
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
from torch.utils.data import Dataset, DataLoader
from pydicom import dcmread
from tqdm.auto import tqdm

log = logging.getLogger(__name__)

HU_MIN, HU_MAX = -1024, 3071
CT_IMAGE_STORAGE = '1.2.840.10008.5.1.4.1.1.2'
WIN_MIN, WIN_MAX = -1000.0, 1000.0
FOV_HU = -1024.0

def hu_to_unit(hu):
    return (np.clip(hu, WIN_MIN, WIN_MAX) - WIN_MIN) / (WIN_MAX - WIN_MIN)

def compute_body_mask(hu_2d: np.ndarray, thresh_hu: float=-500.0) -> np.ndarray:
    fg = ndi.binary_fill_holes(hu_2d > thresh_hu)
    lbl, n_comp = ndi.label(fg)
    if n_comp > 0:
        sizes = ndi.sum(fg, lbl, range(1, n_comp + 1))
        body = lbl == (int(np.argmax(sizes)) + 1)
    else:
        body = hu_2d > FOV_HU
    body = ndi.binary_closing(body, structure=np.ones((5, 5), dtype=bool))

    return ndi.binary_fill_holes(body).astype(np.float32)

def _rescale(ds) -> tuple[float, float]:
    return float(getattr(ds, 'RescaleSlope', 1.0)), float(getattr(ds, 'RescaleIntercept', 0.0))

class Dataset_ChestLDCT(Dataset):
    def __init__(
            self,
            cache_dir: str | os.PathLike,
            patient_ids: Sequence[str],
            n_slices: int=5,
            patch_size: Optional[int]=128,
            augment: bool=True,
            fg_prob: float=0.9,
            fg_hu: float=-500.0,
            kernels: Optional[Sequence[str]]=None,
            manufacturers: Optional[Sequence[str]]=None,
            body_mask: bool=False
    ):
        assert n_slices % 2 == 1, 'n_slices must be odd'
        self.cache = Path(cache_dir)
        self.k = n_slices // 2
        self.patch, self.augment = patch_size, augment
        self.fg_prob, self.fg_hu = fg_prob, fg_hu
        self.body_mask = body_mask

        def keep(value: str, allowed):
            return allowed is None or any(a.lower() in value.lower() for a in allowed)

        self.pids, self.index = [], []
        for pid in patient_ids:
            mfile = self.cache / f'{pid}_meta.json'
            if not mfile.exists():
                log.warning('%s not in cache, skipped', pid)
                continue
            m = json.loads(mfile.read_text())
            if not (keep(m['full']['kernel'], kernels) and keep(m['full']['manufacturer'], manufacturers)):
                continue
            p = len(self.pids)
            self.pids.append(pid)
            self.index.extend((p, z) for z in range(m['n_slices']))
        self._vols: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        log.info('Dataset_ChestLDCT: %d patients, %d slices, patch=%s', len(self.pids), len(self.index), patch_size)

    def _volumes(self, p: int):
        if p not in self._vols:
            pid = self.pids[p]
            self._vols[p] = (np.load(self.cache / f'{pid}_low.npy', mmap_mode='r'),
                             np.load(self.cache / f'{pid}_full.npy', mmap_mode='r'))
        return self._vols[p]

    normalize = staticmethod(hu_to_unit)

    def _crop_origin(self, target_hu: np.ndarray) -> tuple[int, int]:
        H, W = target_hu.shape
        P = self.patch

        if torch.rand(1).item() < self.fg_prob:
            ys, xs = np.nonzero(target_hu[::4, ::4] > self.fg_hu)
            if len(ys):
                ###
                i = torch.randint(len(ys), (1,)).item()
                cy, cx = ys[i] * 4, xs[i] * 4
                y0 = int(np.clip(cy - P//2, 0, H - P))
                x0 = int(np.clip(cx - P//2, 0, W - P))
                return y0, x0

        return (torch.randint(H - P + 1, (1,)).item(),
                torch.randint(W - P + 1, (1,)).item())

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        p, z = self.index[i]
        low, full = self._volumes(p)
        zz = np.clip(np.arange(z - self.k, z + self.k + 1), 0, low.shape[0] - 1)

        tgt = np.asarray(full[z])
        body = compute_body_mask(tgt)[None] if self.body_mask else None
        if self.patch is not None:
            y0, x0 = self._crop_origin(tgt)
            y1, x1 = y0 + self.patch, x0 + self.patch
            inp = np.asarray(low[zz, y0:y1, x0:x1])
            tgt = tgt[y0:y1, x0:x1]
            body = body[:, y0:y1, x0:x1] if body is not None else None
        else:
            y0 = x0 = 0
            inp = np.asarray(low[zz])

        mask = (inp[self.k] > FOV_HU)[None].astype(np.float32)
        if body is not None:
            mask = np.concatenate([mask, body * mask])
        inp = self.normalize(inp.astype(np.float32))
        tgt = self.normalize(tgt.astype(np.float32))[None]

        if self.augment:
            r = torch.randint(0, 2, (3,)).tolist()
            if r[0]:
                inp, tgt, mask = inp[:, :, ::-1], tgt[:, :, ::-1], mask[:, :, ::-1]
            if r[1]:
                inp, tgt, mask = inp[:, ::-1, :], tgt[:, ::-1, :], mask[:, ::-1, :]
            if r[2]:
                inp = inp[::-1]
            k = torch.randint(0, 4, (1,)).item()
            inp, tgt, mask = np.rot90(inp, k, (1, 2)), np.rot90(tgt, k, (1, 2)), np.rot90(mask, k, (1, 2))

        out = {
            'input': torch.from_numpy(np.ascontiguousarray(inp)),
            'target': torch.from_numpy(np.ascontiguousarray(tgt)),
            'mask': torch.from_numpy(np.ascontiguousarray(mask[:1])),
            'patient_id': self.pids[p],
            'slice_idx': z,
            'origin': torch.tensor([y0, x0])
        }
        if self.body_mask:
            out['body'] = torch.from_numpy(np.ascontiguousarray(mask[1:]))

        return out

@dataclass
class PatientRecord:
    patient_id: str
    full_dir: str
    low_dir: str

def _find_dose_dir(study_dir: Path, kind: str) -> Optional[Path]:
    pat = re.compile(rf'{kind}[\s_-]*dose', re.IGNORECASE)
    hits = [d for d in study_dir.iterdir() if d.is_dir() and pat.search(d.name)]
    if len(hits) > 1:
        log.warning("%s: several '%s dose' folders, using %s", study_dir, kind, hits[0].name)

    return hits[0] if hits else None

def scan_patients(data_root: str | os.PathLike, prefix: str='C') -> list[PatientRecord]:
    root = Path(data_root)
    if (root / 'ldct_and_projection_data').is_dir():
        root = root / 'ldct_and_projection_data'

    records, skipped = [], []
    for pdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.upper().startswith(prefix)):
        found = None

        for study in sorted(d for d in pdir.iterdir() if d.is_dir()):
            full, low = _find_dose_dir(study, 'full'), _find_dose_dir(study, 'low')
            if full and low:
                found = PatientRecord(pdir.name, str(full), str(low))
                break
        if found: records.append(found)
        else: skipped.append(pdir.name)

    log.info('Found %d paired chest patients; skipped %d without low-dose: %s',
             len(records), len(skipped), skipped)
    return records

def _z_of(ds) -> float:
    if 'ImagePositionPatient' in ds:
        return float(ds.ImagePositionPatient[2])
    return float(ds.SliceLocation)

def load_series(series_dir: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, dict]:
    slices, uids, h0 = [], set(), None
    files = list(Path(series_dir).iterdir())
    for f in tqdm(files, desc=Path(series_dir).name, unit='file', leave=False, dynamic_ncols=True):
        if not f.is_file():
            continue
        try:
            ds = dcmread(f, force=True)
        except Exception:
            continue
        if 'PixelData' not in ds or str(getattr(ds, 'SOPClassUID', '')) != CT_IMAGE_STORAGE:
            continue
        m, b = _rescale(ds)
        hu = ds.pixel_array.astype(np.float32)*m + b
        slices.append((_z_of(ds), np.clip(np.round(hu), HU_MIN, HU_MAX).astype(np.int16)))
        uids.add(getattr(ds, 'SeriesInstanceUID', None))
        if h0 is None:
            del ds.PixelData
            h0 = ds
    if not slices:
        raise RuntimeError(f'No DICOM images in {series_dir}')

    if len(uids) > 1:
        log.warning('%s contains %d series; mixing them is probably wrong', series_dir, len(uids))

    slices.sort(key=lambda t: t[0])
    z = np.array([t[0] for t in slices], dtype=np.float64)
    if len(np.unique(np.round(z, 3))) != len(z):
        log.warning('%s: duplicate z positions', series_dir)

    vol = np.stack([t[1] for t in slices])
    meta = {
        'manufacturer': str(getattr(h0, 'Manufacturer', '')),
        'model': str(getattr(h0, 'ManufacturerModelName', '')),
        'kernel': str(getattr(h0, 'ConvolutionKernel', '')),
        'slice_thickness': float(getattr(h0, 'SliceThickness', 0) or 0),
        'pixel_spacing': [float(v) for v in getattr(h0, 'PixelSpacing', [0,0])],
        'kvp': float(getattr(h0, 'KVP', 0) or 0)
    }
    return vol, z, meta

def _pair_by_z(z_full: np.ndarray, z_low: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    j = np.searchsorted(z_low, z_full)
    j = np.clip(j, 1, len(z_low) - 1) if len(z_low) > 1 else np.zeros_like(j)
    left = np.abs(z_low[np.maximum(j - 1, 0)] - z_full)
    right = np.abs(z_low[j] - z_full)
    jl = np.where(left <= right, np.maximum(j - 1, 0), j)
    ok = np.abs(z_low[jl] - z_full) <= tol

    return np.nonzero(ok)[0], jl[ok]

def build_cache(
        records: Sequence[PatientRecord],
        cache_dir: str | os.PathLike,
        z_tol: float=0.1,
        overwrite: bool=False
) -> list[str]:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    done = []

    pbar = tqdm(records, desc='Caching patients', unit='patient', dynamic_ncols=True)
    for rec in pbar:
        pbar.set_postfix(pid=rec.patient_id)
        f_full, f_low, f_meta = (cache / f"{rec.patient_id}_{s}" for s in ('full.npy', 'low.npy', 'meta.json'))
        if not overwrite and f_full.exists() and f_low.exists() and f_meta.exists():
            done.append(rec.patient_id)
            continue
        try:
            vf, zf, mf = load_series(rec.full_dir)
            vl, zl, ml = load_series(rec.low_dir)
        except Exception as e:
            log.error('%s: failed to read (%s), skipped', rec.patient_id, e)
            continue
        if vf.shape[1:] != vl.shape[1:]:
            log.error('%s: in-plane size differs %s vs %s, skipped',
                      rec.patient_id, vf.shape, vl.shape)
            continue

        i_f, i_l = _pair_by_z(zf, zl, z_tol)
        if len(i_f) < len(zf) or len(i_l) < len(zl):
            log.warning('%s: %d full / %d low slices, %d matched by z',
                        rec.patient_id, len(zf), len(zl), len(i_f))
        if len(i_f) == 0:
            log.error('%s: no slices matched by z, skipped', rec.patient_id)
            continue

        dz = np.diff(zf[i_f])
        if len(dz) and (dz.max() - dz.min()) > 0.5*max(np.median(dz), 1e-3):
            log.warning('%s: uneven slice spacing after matching (%.2f-%.2f mm)',
                        rec.patient_id, dz.min(), dz.max())

        np.save(f_full, vf[i_f])
        np.save(f_low, vl[i_l])
        meta = {
            **asdict(rec),
            'full': mf,
            'low': ml,
            'n_slices': int(len(i_f)),
            'z': zf[i_f].round(3).tolist()
        }
        f_meta.write_text(json.dumps(meta, indent=1))
        done.append(rec.patient_id)
        log.info('cached %s: %d slices, %s %s',
                 rec.patient_id, len(i_f), mf['manufacturer'], mf['kernel'])

    return done

def _patient_info(patient_ids: Sequence[str], metadata_csv: str | os.PathLike, n_age_bins: int):
    meta = pd.read_csv(metadata_csv, usecols=['PatientID', 'PatientSex', 'PatientAge'], dtype=str)
    meta = meta.drop_duplicates('PatientID').set_index('PatientID').reindex(list(patient_ids))
    info = pd.DataFrame(index=meta.index)
    info['sex'] = meta['PatientSex'].fillna('U')
    info['age'] = pd.to_numeric(meta['PatientAge'].str.extract(r'^(\d+)Y$', expand=False), errors='coerce')
    age_bin = pd.qcut(info['age'], n_age_bins, labels=False, duplicates='drop')
    info['stratum'] = info['sex'] + '_' + age_bin.map(lambda b: 'U' if pd.isna(b) else f'A{int(b)}')
    missing = info['age'].isna() | (info['sex'] == 'U')
    if missing.any():
        log.warning('%d patients without sex/age in metadata: %s', missing.sum(), info.index[missing].tolist())

    return info

def _largest_remainder(ideal: np.ndarray) -> np.ndarray:
    out = np.floor(ideal).astype(int)
    rest = int(round(ideal.sum())) - out.sum()
    out[np.argsort(-(ideal - out), kind='stable')[:rest]] += 1

    return out

def split_patients(
        patient_ids: Sequence[str],
        ratios=(0.8, 0.1, 0.1),
        seed: int=21,
        metadata_csv: Optional[str | os.PathLike]=None,
        n_age_bins: int=3
) -> dict[str, list[str]]:
    ids = sorted(patient_ids)
    rng = np.random.default_rng(seed)
    names = ('train', 'val', 'test')
    r = np.asarray(ratios, dtype=np.float64) / np.sum(ratios)

    info = None
    if metadata_csv is not None and Path(metadata_csv).exists():
        info = _patient_info(ids, metadata_csv, n_age_bins)
        groups = {k: sorted(v) for k, v in info.groupby('stratum').groups.items()}
    else:
        if metadata_csv is not None:
            log.warning('%s not found, falling back to random split', metadata_csv)
        groups = {'all': ids}

    strata = sorted(groups)
    ideal = np.array([[len(groups[st]) * ri for ri in r] for st in strata])
    alloc = np.floor(ideal).astype(int)
    row_def = np.array([len(groups[st]) for st in strata]) - alloc.sum(1)
    col_def = _largest_remainder(len(ids) * r) - alloc.sum(0)
    frac = ideal - alloc
    order = np.lexsort((rng.random(frac.size), -frac.ravel()))
    for flat in order:
        i, k = divmod(int(flat), len(names))
        if row_def[i] > 0 and col_def[k] > 0:
            alloc[i, k] += 1
            row_def[i] -= 1
            col_def[k] -= 1

    splits = {n: [] for n in names}
    for i, st in enumerate(strata):
        members = list(groups[st])
        rng.shuffle(members)
        bounds = np.cumsum(alloc[i])
        for k, n in enumerate(names):
            splits[n].extend(members[bounds[k] - alloc[i, k]:bounds[k]])
    splits = {n: sorted(v) for n, v in splits.items()}

    for n, v in splits.items():
        if info is not None and v:
            sub = info.loc[v]
            log.info('%s: %d patients, sex %s, age mean %.1f [%d-%d]', n, len(v),
                     sub['sex'].value_counts().to_dict(), sub['age'].mean(), sub['age'].min(), sub['age'].max())
        else:
            log.info('%s: %d patients', n, len(v))

    return splits

def _check_disjoint(splits: dict[str, list[str]]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(splits[a]) & set(splits[b])
            if both:
                raise ValueError(f'patients in both {a} and {b}: {sorted(both)}')

def get_loader(
        data_root: str | os.PathLike = 'data/Chest-LDCT-data',
        split: str='train',
        batch_size: int=16,
        num_workers: int=4,
        n_slices: int=5,
        patch_size: Optional[int]=128,
        cache_dir: Optional[str | os.PathLike]=None,
        split_ratios: Sequence[float]=(0.8, 0.1, 0.1),
        seed: int=21,
        n_age_bins: int=3,
        patient_ids: Optional[Sequence[str]]=None,
        **kwargs,
) -> DataLoader:
    assert split in ('train', 'val', 'test')
    cache_dir = Path(cache_dir or Path(data_root) / 'cache_2p5d')

    split_file = cache_dir / 'splits.json'
    if patient_ids is None:
        metadata_csv = Path(data_root) / 'metadata' / 'metadata.csv'
        settings = {
            'method': 'sex_age_stratified' if metadata_csv.exists() else 'random',
            'seed': int(seed),
            'ratios': [float(r) for r in split_ratios],
            'n_age_bins': int(n_age_bins)
        }
        if split_file.exists():
            saved = json.loads(split_file.read_text())
            if 'settings' not in saved:
                log.warning('%s has no saved split settings, cannot verify seed/ratios', split_file)
            elif saved['settings'] != settings:
                raise ValueError(f"{split_file} was made with {saved['settings']}, current call uses {settings}; "
                                 'delete it to re-split or use the matching settings')
            splits = {k: saved[k] for k in ('train', 'val', 'test')}
        else:
            records = scan_patients(data_root)
            cached = build_cache(records, cache_dir)
            splits = split_patients(cached, split_ratios, seed, metadata_csv=metadata_csv, n_age_bins=n_age_bins)
            split_file.write_text(json.dumps({'settings': settings, **splits}, indent=1))
            log.info('splits: %s', {k: len(v) for k, v in splits.items()})
        _check_disjoint(splits)
        patient_ids = splits[split]

    train = split == 'train'
    ds = Dataset_ChestLDCT(
        cache_dir, patient_ids, n_slices=n_slices,
        patch_size=patch_size if train else kwargs.pop('eval_patch_size', None),
        augment=kwargs.pop('augment', train),
        **kwargs,
    )

    return DataLoader(
        ds, batch_size=batch_size, shuffle=train, drop_last=train,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )