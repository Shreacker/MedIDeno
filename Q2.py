###
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from Q1 import base_parser, build_env, make_loader, mean_ci, pick_slices, setup_run, test_dataset
from data_utils.IQACandidates import PACK_SCALE, body_bbox
from main import rollout, sequences
from policynet.actions import ACTION_IDS, N_ACTIONS, apply_action
from policynet.policy import PolicyNet
from utils.iqa_metrics import METRIC_NAMES, FourHeadScorer
from utils.utilities import check_split, get_model

log = logging.getLogger('Q2')
HEADS = [n.removeprefix('m_') for n in METRIC_NAMES]
IMAGES = ['low_dose', 'denoiser', 'ppo']
PAIRS = [('ppo', 'low_dose'), ('ppo', 'denoiser'), ('denoiser', 'low_dose')]
COLORS = {'low_dose': '#00b894', 'denoiser': '#f47230', 'ppo': '#257de0'}

def run_config(ckpt: Path) -> dict:
    path = ckpt.parent.parent / 'config.json'
    if not path.exists():
        raise FileNotFoundError(f'{path} does not exist, it is needed to rebuild the model in {ckpt}')

    return json.loads(path.read_text())

def load_grader(path: Path, device) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck.get('metric_names', METRIC_NAMES) != METRIC_NAMES:
        raise ValueError(f"{path} predicts {ck['metric_names']}, expected {METRIC_NAMES}")
    model = get_model(ck.get('model_config') or run_config(path)['model_config'], device)
    model.load_state_dict(ck['model'])

    return model.eval().requires_grad_(False), run_config(path)

@torch.no_grad()
def grade(grader, images: torch.Tensor, body: torch.Tensor, cfg: dict, amp: bool) -> torch.Tensor:
    y0, y1, x0, x1 = body_bbox(body[0, 0].cpu().numpy(), cfg['bbox_margin'], cfg['crop_size'])
    x = (images[..., y0:y1, x0:x1].clamp(0, 1) * PACK_SCALE).round() / PACK_SCALE
    m = body[..., y0:y1, x0:x1].expand_as(x)
    with torch.autocast(x.device.type, enabled=amp):
        p = grader(torch.cat([x, m], dim=1))

    return p.float()

def to_raw(scores: np.ndarray) -> dict:
    return {'raw_GMSD': float(-np.log(max(scores[1], 1e-12))), 'raw_LPIPS': float(1.0 - scores[3])}

def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, patients = [], []
    for image in IMAGES:
        d = df[df['image'] == image]
        for h in [*HEADS, 'mean']:
            err = d['mae'] if h == 'mean' else d[f'{h}_abs_err']
            row = {'image': image, 'metric': h, 'n_slices': len(d),
                   **{f'mae_{k}' if k != 'mean' else 'mae': v for k, v in mean_ci(err, d['patient_id']).items()}}
            if h != 'mean':
                p, t = d[f'{h}_pred'], d[f'{h}_true']
                within = [spearmanr(g[f'{h}_pred'], g[f'{h}_true']).statistic for _, g in d.groupby('patient_id')
                          if len(g) > 2]
                row.update({'pred_mean': p.mean(), 'true_mean': t.mean(), 'bias_pred_minus_true': (p - t).mean(),
                            'spearman': spearmanr(p, t).statistic if len(d) > 2 else np.nan,
                            'spearman_within_patient': float(np.mean(within)) if within else np.nan})
            rows.append(row)
        cols = [f'{h}_{s}' for h in HEADS for s in ('pred', 'true', 'abs_err')] + ['mae']
        g = d.groupby('patient_id')
        patients.append(g[cols].mean().assign(image=image, n_slices=g.size()).reset_index())

    return pd.DataFrame(rows), pd.concat(patients, ignore_index=True)

def ranking(df: pd.DataFrame) -> pd.DataFrame:
    wide = df.pivot(index=['patient_id', 'slice_idx'], columns='image')
    rows = []
    for a, b in PAIRS:
        for h in HEADS:
            true = wide[f'{h}_true'][a] - wide[f'{h}_true'][b]
            pred = wide[f'{h}_pred'][a] - wide[f'{h}_pred'][b]
            valid = true.abs() > 1e-6
            same = (np.sign(true) == np.sign(pred))[valid].astype(float)
            ci = mean_ci(100 * same, same.index.get_level_values('patient_id'))
            rows.append({'image_a': a, 'image_b': b, 'metric': h, 'n_slices': int(valid.sum()),
                         'true_prefers_a_pct': 100 * float((true > 0).mean()),
                         'grader_prefers_a_pct': 100 * float((pred > 0).mean()),
                         'agreement_pct': ci['mean'],
                         'agreement_worst_patient_pct': 100 * same.groupby(level='patient_id').mean().min(),
                         'true_gap': true.mean(), 'grader_gap': pred.mean()})

    return pd.DataFrame(rows)

def save_scatter(path: Path, df: pd.DataFrame, summary: pd.DataFrame) -> None:
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.2 * len(HEADS), 4.8), layout='constrained')
    stats = summary.set_index(['image', 'metric'])
    for ax, h in zip(fig.subplots(1, len(HEADS)), HEADS):
        vals = df[[f'{h}_pred', f'{h}_true']].to_numpy()
        lo, hi = vals.min(), vals.max()
        pad = 0.04 * max(hi - lo, 1e-3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='#666666', lw=1, ls='--', zorder=1)
        for image in IMAGES:
            d = df[df['image'] == image]
            ax.scatter(d[f'{h}_true'], d[f'{h}_pred'], s=9, alpha=0.45, color=COLORS[image], lw=0,
                       label=image.replace('_', ' ').replace('ppo', 'PPO'), zorder=2)
        s = stats.loc[('ppo', h)]
        name = {'GMSD': 'exp(-GMSD)', 'LPIPS': '1 - LPIPS'}.get(h, h)
        ax.set(title=f"{name}\nPPO: MAE {s['mae']:.3f}, Spearman {s['spearman']:.2f}", xlabel='true (against full dose)',
               ylabel='predicted by the grader', xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), aspect='equal')
        ax.grid(color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc='outside lower center', ncols=len(IMAGES), frameon=False, markerscale=2.5)
    for h in legend.legend_handles:
        h.set_alpha(1)
    fig.savefig(path, dpi=150)

@torch.no_grad()
def main(args: argparse.Namespace) -> None:
    grader_ckpt, ppo_ckpt = Path(args.grader_ckpt), Path(args.ppo_ckpt)
    for p in (grader_ckpt, ppo_ckpt):
        if not p.exists():
            raise FileNotFoundError(f'{p} does not exist')
    config, ppo_cfg = json.loads(Path(args.config).read_text()), run_config(ppo_ckpt)
    config = {**config, **{k: ppo_cfg[k] for k in ('env_config', 'policy_config', 'n_slices')}}

    run_name = ppo_ckpt.parent.parent.name
    if args.slices_per_patient > 0:
        run_name += f'_n{args.slices_per_patient}'
    if args.comment:
        run_name += f'_{args.comment}'
    run_dir = Path(args.output_dir) / run_name
    device, amp, gpus = setup_run(args, run_dir, config)
    (run_dir / 'args.json').write_text(json.dumps(vars(args), indent=1))
    (run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    check_split(Path(args.cache_dir or config['cache_dir']), grader_ckpt.parent.parent)

    grader, grader_cfg = load_grader(grader_ckpt, device)
    env = build_env(config, device, amp, gpus)
    policy = PolicyNet(env.obs_channels, N_ACTIONS, env.max_steps, **config['policy_config']).to(device)
    policy.load_state_dict(torch.load(ppo_ckpt, map_location='cpu', weights_only=False)['policy'])
    scorer = FourHeadScorer(device, grader_cfg['lpips_net'], args.lpips_dir)
    dataset = test_dataset(config, args)
    idx = pick_slices(dataset, args.slices_per_patient)
    log.info('run=%s device=%s test slices=%d grader=%s ppo=%s', run_name, device, len(idx), grader_ckpt, ppo_ckpt)

    rows = []
    for b in tqdm(make_loader(dataset, idx, config, args), desc='[Q2]', unit='batch', dynamic_ncols=True):
        traj, _ = rollout(env, policy, b, amp, greedy=True)
        chains = sequences(traj)
        images = torch.stack([env.x0, apply_action(ACTION_IDS.index('den'), env.x0, env.cx, env.model), env.x], 1)
        for i, (pid, z) in enumerate(zip(b['patient_id'], b['slice_idx'].tolist())):
            body = env.rmask[i:i + 1]
            pred = grade(grader, images[i], body, grader_cfg, amp).cpu().numpy()
            true = scorer(images[i], env.y[i:i + 1], body).float().cpu().numpy()
            for image, p, t in zip(IMAGES, pred, true):
                err = np.abs(p - t)
                row = {'patient_id': pid, 'slice_idx': z, 'image': image,
                       'sequence': {'ppo': chains[i], 'denoiser': 'den'}.get(image, '')}
                for k, h in enumerate(HEADS):
                    row.update({f'{h}_pred': float(p[k]), f'{h}_true': float(t[k]), f'{h}_abs_err': float(err[k])})
                row['mae'] = float(err.mean())
                row.update({f'{k}_pred': v for k, v in to_raw(p).items()})
                row.update({f'{k}_true': v for k, v in to_raw(t).items()})
                rows.append(row)

    df = pd.DataFrame(rows)
    df[df['image'] == 'ppo'].drop(columns='image').to_csv(run_dir / 'per_slice_ppo.csv', index=False)
    df[df['image'] != 'ppo'].to_csv(run_dir / 'per_slice_references.csv', index=False)
    summary, patients = summarize(df)
    ranks = ranking(df)
    summary.to_csv(run_dir / 'summary.csv', index=False)
    patients.to_csv(run_dir / 'per_patient.csv', index=False)
    ranks.to_csv(run_dir / 'ranking.csv', index=False)
    save_scatter(run_dir / 'pred_vs_true.png', df, summary)

    log.info('grader against the true scores:\n%s', summary.round(4).to_string(index=False))
    log.info('does the grader prefer the same image as the true score:\n%s', ranks.round(4).to_string(index=False))
    log.info('saved to %s', run_dir)

if __name__ == '__main__':
    parser = base_parser('Q2: is the grader an objective judge of PPO outputs on the test set',
                         './results/ResearchQuestions/Q2', 0)
    parser.add_argument('--grader_ckpt', type=str,
                        default='./results/Grader_ep100_bs16/weights/Grader.kaggle_ep100_bs16_kaggle_best.pt')
    parser.add_argument('--ppo_ckpt', type=str,
                        default='./results/PPO_ep100_bs16_patOff/weights/PPO_ep100_bs16_patOff_best.pt')
    parser.add_argument('--lpips_dir', type=str, default='./models/checkpoints/LPIPS')

    with logging_redirect_tqdm():
        main(parser.parse_args())
