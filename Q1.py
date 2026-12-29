import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from torch.utils.data import DataLoader, Subset
from tqdm.contrib.logging import logging_redirect_tqdm

from data_utils.ChestLDCT import get_loader
from main import evaluate_policy
from policynet.actions import ACTION_IDS, N_ACTIONS, STOP
from policynet.env import CTDenoiseEnv, RewardConfig, load_denoiser
from utils.utilities import log_launch, select_gpus, set_seed, setup_logging

log = logging.getLogger('Q1')
KEYS = ['patient_id', 'slice_idx']
METRICS = ['psnr', 'ssim', 'return', 'steps']

class RandomPolicy(torch.nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.gen = torch.Generator().manual_seed(seed)

    def forward(self, image: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.rand(len(image), N_ACTIONS, generator=self.gen)

        return scores.to(image.device), torch.zeros(len(image), device=image.device)

class FixedPolicy(torch.nn.Module):
    def __init__(self, chain: list[int], max_steps: int):
        super().__init__()
        self.register_buffer('chain', torch.tensor(chain + [STOP] * (max_steps + 1 - len(chain))))

    def forward(self, image: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.chain[(history != N_ACTIONS).sum(1)]

        return torch.nn.functional.one_hot(a, N_ACTIONS).float(), torch.zeros(len(image), device=image.device)

def parse_chain(text: str | None, max_steps: int | None=None) -> list[str]:
    names = [n.strip() for n in (text or '').split(',') if n.strip()]
    tools = [n for n in ACTION_IDS if n != 'stop']
    bad = [n for n in names if n not in tools]
    if not names or bad:
        raise ValueError(f'a chain needs one or more tools from {tools}' + (f', got {bad}' if bad else ''))
    if max_steps is not None and len(names) > max_steps:
        raise ValueError(f'the chain has {len(names)} tools but max_steps in the config is {max_steps}')

    return names

def mean_ci(values, patients) -> dict:
    d = pd.DataFrame({'v': np.asarray(values, dtype=float), 'p': np.asarray(patients)}).dropna()
    def interval(x):
        half = student_t.ppf(0.975, len(x) - 1) * x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan
        return x.mean() - half, x.mean() + half
    per_patient = d.groupby('p')['v'].mean()
    slice_lo, slice_hi = interval(d['v'])
    patient_lo, patient_hi = interval(per_patient)

    return {'mean': d['v'].mean(), 'slice_ci_low': slice_lo, 'slice_ci_high': slice_hi,
            'patient_mean': per_patient.mean(), 'patient_ci_low': patient_lo, 'patient_ci_high': patient_hi}

def setup_run(args, run_dir: Path, config: dict) -> tuple[torch.device, bool, list[int]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir)
    set_seed(args.seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    gpus = select_gpus(device, args.n_gpus)
    log_launch(run_dir, 'eval', args, config, gpus)

    return device, args.amp and device.type == 'cuda', gpus

def build_env(config: dict, device, amp: bool, gpus: list[int]) -> CTDenoiseEnv:
    denoiser = load_denoiser(config['denoiser_config'], config['denoiser_ckpt'], device, amp)
    if len(gpus) > 1:
        denoiser.model = torch.nn.DataParallel(denoiser.model, device_ids=gpus)
    env_cfg = config['env_config']

    return CTDenoiseEnv(denoiser, env_cfg['max_steps'], RewardConfig(**env_cfg['reward']), device=device)

def test_dataset(config: dict, args):
    return get_loader(split='test', num_workers=0, data_root=config['data_root'],
                      cache_dir=args.cache_dir or config['cache_dir'], n_slices=config['n_slices'], seed=args.seed,
                      body_mask=True).dataset

def pick_slices(dataset, per_patient: int) -> list[int]:
    by_patient = {}
    for i, (p, _) in enumerate(dataset.index):
        by_patient.setdefault(p, []).append(i)
    out = []
    for idx in by_patient.values():
        k = len(idx) if per_patient <= 0 else min(per_patient, len(idx))
        out += [idx[int((j + 0.5) * len(idx) / k)] for j in range(k)]

    return out

def make_loader(dataset, idx: list[int], config: dict, args) -> DataLoader:
    return DataLoader(Subset(dataset, idx), batch_size=config['val_batch_size'], shuffle=False,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

def base_parser(description: str, output_dir: str, slices_per_patient: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', type=str, default='config/PPO.conf')
    p.add_argument('--cache_dir', type=str, default=None)
    p.add_argument('--output_dir', type=str, default=output_dir)
    p.add_argument('--slices_per_patient', type=int, default=slices_per_patient,
                   help=f'evenly spaced test slices per patient, 0 uses all (default: {slices_per_patient})')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=21, help='data split seed')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--n_gpus', type=int, default=None)
    p.add_argument('--comment', type=str, default=None)

    return p

def load_ppo(ppo_dir: Path) -> pd.DataFrame:
    path = ppo_dir / 'test_slices.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} does not exist, run main.py --eval for this PPO run first')

    return pd.read_csv(path, dtype={'patient_id': str})

def join_ppo(df: pd.DataFrame, ppo: pd.DataFrame, name: str) -> pd.DataFrame:
    m = df.merge(ppo, on=KEYS, suffixes=('', '_ppo'), how='left', validate='one_to_one')
    if m['psnr_ppo'].isna().any():
        raise ValueError(f"{name}: {int(m['psnr_ppo'].isna().sum())} slices are missing from the PPO results")
    for k in ('ldct_psnr', 'denoiser_psnr'):
        gap = (m[k] - m[f'{k}_ppo']).abs().max()
        if gap > 0.05:
            raise ValueError(f'{name}: {k} differs from the PPO results by up to {gap:.3f} dB, '
                             'the two runs did not use the same data, denoiser or mask')

    return m

def compare(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in METRICS:
        diff = m[f'{k}_ppo'] - m[k]
        by_patient = diff.groupby(m['patient_id']).mean()
        rows.append({'metric': k, 'baseline_mean': m[k].mean(), 'ppo_mean': m[f'{k}_ppo'].mean(),
                     **{f'ppo_minus_baseline_{n}': v for n, v in mean_ci(diff, m['patient_id']).items()},
                     'patients_ppo_higher': int((by_patient > 0).sum()), 'n_patients': len(by_patient),
                     'slices_ppo_higher_pct': 100 * float((diff > 0).mean())})

    return pd.DataFrame(rows)

def write_summary(root: Path, ppo: pd.DataFrame, ppo_name: str) -> pd.DataFrame:
    def row(method, d, prefix=''):
        cols = {k: d[f'{prefix}{k}'].mean() for k in METRICS if f'{prefix}{k}' in d}
        return {'method': method, 'n_slices': len(d), **cols}
    rows = [row('low dose', ppo, 'ldct_'), row('denoiser alone', ppo, 'denoiser_'), row(ppo_name, ppo)]
    for f in sorted(root.glob('*/test_slices.csv')):
        d = pd.read_csv(f, dtype={'patient_id': str})
        try:
            c = compare(join_ppo(d, ppo, f.parent.name)).set_index('metric')
        except ValueError as e:
            log.warning('left out of the summary: %s', e)
            continue
        extra = {f'ppo_minus_this_{k}{s}': c.loc[k, f'ppo_minus_baseline_{n}'] for k in ('psnr', 'ssim')
                 for s, n in (('', 'mean'), ('_patient_ci_low', 'patient_ci_low'),
                              ('_patient_ci_high', 'patient_ci_high'))}
        rows.append({**row(f.parent.name, d), **extra})
    table = pd.DataFrame(rows)
    table.to_csv(root / 'summary.csv', index=False)

    return table

def main(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text())
    max_steps = config['env_config']['max_steps']
    if args.policy == 'fixed':
        chain = parse_chain(args.chain, max_steps)
        run_name = 'Fixed_' + '-'.join(chain)
        policy = FixedPolicy([ACTION_IDS.index(n) for n in chain], max_steps)
    else:
        if args.chain:
            raise ValueError('--chain only works with --policy fixed')
        run_name = f'Random_T{max_steps}_s{args.policy_seed}'
        policy = RandomPolicy(args.policy_seed)
    if args.slices_per_patient > 0:
        run_name += f'_n{args.slices_per_patient}'
    if args.comment:
        run_name += f'_{args.comment}'

    ppo_dir = Path(args.ppo_dir)
    ppo = load_ppo(ppo_dir)
    ppo_cfg = json.loads((ppo_dir / 'config.json').read_text())
    if ppo_cfg['env_config'] != config['env_config']:
        raise ValueError(f"env_config in {args.config} differs from {ppo_dir / 'config.json'}, "
                         'the comparison needs the same max_steps and reward')

    root = Path(args.output_dir)
    run_dir = root / run_name
    device, amp, gpus = setup_run(args, run_dir, config)
    (run_dir / 'args.json').write_text(json.dumps(vars(args), indent=1))
    (run_dir / 'config.json').write_text(json.dumps(config, indent=1))

    env = build_env(config, device, amp, gpus)
    dataset = test_dataset(config, args)
    idx = pick_slices(dataset, args.slices_per_patient)
    log.info('run=%s device=%s test slices=%d compared with %s', run_name, device, len(idx), ppo_dir)

    rows = []
    test, seqs = evaluate_policy(env, policy.to(device), make_loader(dataset, idx, config, args), amp,
                                 desc=f'[{run_name}]', rows=rows)
    df = pd.DataFrame(rows).astype({'patient_id': str})
    df.to_csv(run_dir / 'test_slices.csv', index=False)
    (run_dir / 'eval_scores.txt').write_text(json.dumps({**test, 'sequences': seqs.most_common(20)}, indent=1))

    m = join_ppo(df, ppo, run_name)
    groups = m.groupby('patient_id')
    per_patient = groups[[c for k in METRICS for c in (k, f'{k}_ppo')]].mean()
    for k in METRICS:
        per_patient[f'{k}_ppo_minus_baseline'] = per_patient[f'{k}_ppo'] - per_patient[k]
    per_patient.insert(0, 'n_slices', groups.size())
    per_patient.to_csv(run_dir / 'per_patient_vs_ppo.csv')
    table = compare(m)
    table.to_csv(run_dir / 'comparison_vs_ppo.csv', index=False)

    log.info('test | %s', ' '.join(f'{k}={v:.4g}' for k, v in test.items()))
    log.info('top sequences: %s', seqs.most_common(5))
    log.info('PPO minus %s:\n%s', run_name, table.round(4).to_string(index=False))
    log.info('all runs so far:\n%s', write_summary(root, ppo, ppo_dir.name).round(4).to_string(index=False))
    log.info('saved to %s', run_dir)

if __name__ == '__main__':
    parser = base_parser('Q1: is PPO better than a fixed chain or a random policy on the test set',
                         './results/ResearchQuestions/Q1', 0)
    parser.add_argument('--policy', type=str, choices=['fixed', 'random'], required=True)
    parser.add_argument('--chain', type=str, default=None,
                        help='comma-separated tools for --policy fixed, e.g. den_half,tv,den')
    parser.add_argument('--policy_seed', type=int, default=0, help='seed of the random policy')
    parser.add_argument('--ppo_dir', type=str, default='./results/PPO_ep100_bs16_patOff',
                        help='PPO run folder with test_slices.csv and config.json')

    with logging_redirect_tqdm():
        main(parser.parse_args())
