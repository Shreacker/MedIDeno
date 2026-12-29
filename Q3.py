###
import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from Q1 import base_parser, build_env, make_loader, mean_ci, parse_chain, pick_slices, setup_run, test_dataset
from policynet.actions import ACTION_IDS, apply_action, estimate_sigma, guide
from utils.utilities import masked_mean

log = logging.getLogger('Q3')
KEYS = ['patient_id', 'slice_idx']
TOOLS = [n for n in ACTION_IDS if n != 'stop']
TERMS = ['mse', 'ssim', 'gms']
VALUES = ['gain', *[f'gain_{m}' for m in TERMS], 'psnr', 'ssim', 'gms', 'sigma_hu']
SEP = ' > '
HU = 2000.0
MIN_SPEARMAN_SLICES = 5

def build_tree(chains: list[tuple]) -> dict:
    tree = {}
    for c in chains:
        node = tree
        for tool in c:
            node = node.setdefault(tool, {})

    return tree

def quality_rows(env, x: torch.Tensor, sigma: torch.Tensor | None) -> dict:
    q, q0, cfg = env._quality(x), env.q0, env.cfg
    parts = {'mse': cfg.w_mse * (q0['mse'] - q['mse']) / q0['mse'].clamp_min(1e-12),
             'ssim': cfg.w_ssim * (q['ssim'] - q0['ssim']), 'gms': cfg.w_gms * (q['gms'] - q0['gms'])}
    out = {'gain': sum(parts.values()), **{f'gain_{k}': v for k, v in parts.items()},
           'psnr': 10 * torch.log10(1.0 / q['mse'].clamp_min(1e-12)), 'ssim': q['ssim'], 'gms': q['gms'],
           'sigma_hu': torch.full_like(q['mse'], torch.nan) if sigma is None else masked_mean(sigma, env.rmask) * HU}

    return {k: v.tolist() for k, v in out.items()}

@torch.no_grad()
def run_tree(env, x: torch.Tensor, tree: dict, chain: tuple, out: dict) -> None:
    g = guide(x) if tree else None
    sigma = estimate_sigma(x, g) if tree else None
    out[chain] = quality_rows(env, x, sigma)
    for tool, sub in tree.items():
        x_new = apply_action(ACTION_IDS.index(tool), x, env.cx, env.model, g, sigma)
        run_tree(env, x_new, sub, (*chain, tool), out)

def verdict(by_patient: pd.Series, up: str, down: str) -> str:
    return up if (by_patient > 0).all() else down if (by_patient < 0).all() else 'mixed'

def effect(diff: pd.Series) -> dict:
    by_patient = diff.groupby(level='patient_id').mean()
    ci = mean_ci(diff, diff.index.get_level_values('patient_id'))

    return {'mean': by_patient.mean(), 'ci_low': ci['patient_ci_low'], 'ci_high': ci['patient_ci_high'],
            'patients_positive': int((by_patient > 0).sum()), 'by_patient': by_patient}

def patient_mean(d: pd.DataFrame | pd.Series):
    return d.groupby(level='patient_id').mean().mean()

def analyse_singles(tab: dict) -> pd.DataFrame:
    rows = [{'tool': t, **{k: patient_mean(tab[k][t]) for k in ('gain', *[f'gain_{m}' for m in TERMS], 'psnr', 'ssim', 'gms')}}
            for t in TOOLS]

    return pd.DataFrame(rows).sort_values('gain', ascending=False, ignore_index=True)

def analyse_pairs(tab: dict, singles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    alone, pairs, patients = singles.set_index('tool')['gain'], [], []
    for a in TOOLS:
        for b in TOOLS:
            pair, best = f'{a}{SEP}{b}', a if alone[a] >= alone[b] else b
            s = effect(tab['gain'][pair] - tab['gain'][best])
            pairs.append({'first': a, 'second': b, 'gain': patient_mean(tab['gain'][pair]),
                          'gain_first_alone': alone[a], 'gain_second_alone': alone[b], 'best_alone': best,
                          'S': s['mean'], 'S_ci_low': s['ci_low'], 'S_ci_high': s['ci_high'],
                          'patients_positive': s['patients_positive'],
                          'verdict': verdict(s['by_patient'], 'supportive', 'suppressive'),
                          **{f'S_{m}': patient_mean(tab[f'gain_{m}'][pair] - tab[f'gain_{m}'][best]) for m in TERMS},
                          'psnr': patient_mean(tab['psnr'][pair]), 'ssim': patient_mean(tab['ssim'][pair]),
                          'gms': patient_mean(tab['gms'][pair])})
            patients.append({'first': a, 'second': b, **s['by_patient'].to_dict()})

    return pd.DataFrame(pairs), pd.DataFrame(patients)

def analyse_order(tab: dict) -> pd.DataFrame:
    rows = []
    for i, a in enumerate(TOOLS):
        for b in TOOLS[i + 1:]:
            ab, ba = tab['gain'][f'{a}{SEP}{b}'], tab['gain'][f'{b}{SEP}{a}']
            first, second = (a, b) if patient_mean(ab - ba) >= 0 else (b, a)
            e = effect((ab - ba) if first == a else (ba - ab))
            rows.append({'better_first': first, 'better_second': second, 'order_effect': e['mean'],
                         'ci_low': e['ci_low'], 'ci_high': e['ci_high'], 'patients_agree': e['patients_positive'],
                         'verdict': verdict(e['by_patient'], 'order matters', 'order matters')})

    return pd.DataFrame(rows).sort_values('order_effect', ascending=False, ignore_index=True)

def analyse_removal(tab: dict, chains: list[tuple]) -> pd.DataFrame:
    rows = []
    for c in chains:
        full = SEP.join(c)
        for i in range(len(c)):
            rest = SEP.join(c[:i] + c[i + 1:])
            e = effect(tab['gain'][full] - tab['gain'][rest])
            rows.append({'chain': full, 'removed': c[i], 'position': i + 1, 'remaining': rest,
                         'gain_full': patient_mean(tab['gain'][full]), 'gain_without': patient_mean(tab['gain'][rest]),
                         'contribution': e['mean'], 'ci_low': e['ci_low'], 'ci_high': e['ci_high'],
                         'patients_positive': e['patients_positive'],
                         'verdict': verdict(e['by_patient'], 'tool helps', 'tool hurts'),
                         **{f'contribution_{m}': patient_mean(tab[f'gain_{m}'][full] - tab[f'gain_{m}'][rest])
                            for m in (*TERMS,)},
                         'psnr_change': patient_mean(tab['psnr'][full] - tab['psnr'][rest])})

    return pd.DataFrame(rows)

def analyse_noise(tab: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    slices = []
    for t in ['', *TOOLS]:
        after = f'{t}{SEP}den' if t else 'den'
        slices.append(pd.DataFrame({'before_den': t or 'nothing', 'sigma_before_hu': tab['sigma_hu'][t],
                                    'gain_before_den': tab['gain'][t], 'gain_after_den': tab['gain'][after],
                                    'den_improvement': tab['gain'][after] - tab['gain'][t]}).reset_index())
    slices = pd.concat(slices, ignore_index=True)
    cols = ['sigma_before_hu', 'gain_before_den', 'gain_after_den', 'den_improvement']
    means = slices.groupby(['before_den', 'patient_id'])[cols].mean().groupby(level=0).mean()
    within = {}
    for t, g in slices.groupby('before_den'):
        within[t] = {c: spearmanr(g['sigma_before_hu'], g[c]).statistic if len(g) >= MIN_SPEARMAN_SLICES else np.nan
                     for c in cols[2:]}
    means['spearman_sigma_vs_final_gain'] = [within[t]['gain_after_den'] for t in means.index]
    means['spearman_sigma_vs_improvement'] = [within[t]['den_improvement'] for t in means.index]
    corr = {f'across_tools_sigma_vs_{c}': float(spearmanr(means['sigma_before_hu'], means[c]).statistic) for c in cols[2:]}

    return slices, means.sort_values('sigma_before_hu').reset_index(), corr

def save_heatmaps(path: Path, pairs: pd.DataFrame) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    blues = LinearSegmentedColormap.from_list('seq', ['#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
    diverging = LinearSegmentedColormap.from_list('div', ['#dc3c3d', '#efefef', '#257de0'])
    grid = lambda c: pairs.pivot(index='first', columns='second', values=c).loc[TOOLS, TOOLS]
    s, gain, verdicts = grid('S'), grid('gain'), grid('verdict')
    lim = max(float(np.percentile(s.abs(), 90)), 1e-3)
    fig = Figure(figsize=(19, 8.6), layout='constrained')
    panels = ((s, diverging, -lim, lim, 'Interaction S: pair compared with its better tool alone\n'
               'blue = supportive, red = suppressive, * = all patients agree', 'S', 'both'),
              (gain, blues, float(np.percentile(gain, 10)), float(gain.to_numpy().max()),
               'Final gain of the pair\nhigher is better, low dose = 0', 'gain', 'min'))
    for ax, (d, cmap, lo, hi, title, label, extend) in zip(fig.subplots(1, 2), panels):
        v = d.to_numpy()
        im = ax.imshow(v, cmap=cmap, vmin=lo, vmax=hi)
        for i in range(len(TOOLS)):
            for j in range(len(TOOLS)):
                r, g, b, _ = im.cmap(im.norm(v[i, j]))
                star = '*' if label == 'S' and verdicts.iloc[i, j] != 'mixed' else ''
                ax.text(j, i, f'{v[i, j]:.2f}{star}' if label == 'gain' else f'{v[i, j]:+.3f}{star}', ha='center',
                        va='center', fontsize=7.5, color='#191919' if 0.3 * r + 0.59 * g + 0.11 * b > 0.55 else 'white')
        ax.set_xticks(range(len(TOOLS)), TOOLS, rotation=40, ha='right')
        ax.set_yticks(range(len(TOOLS)), TOOLS)
        ax.set_xticks(np.arange(-0.5, len(TOOLS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(TOOLS)), minor=True)
        ax.grid(which='minor', color='white', lw=2)
        ax.tick_params(which='both', length=0)
        ax.spines[:].set_visible(False)
        ax.set(xlabel='second tool', ylabel='first tool')
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.75, label=label, extend=extend)
    fig.savefig(path, dpi=150)

def save_noise_plot(path: Path, means: pd.DataFrame) -> None:
    from matplotlib.figure import Figure
    fig = Figure(figsize=(14, 6), layout='constrained')
    panels = (('den_improvement', 'Improvement added by the denoiser'), ('gain_after_den', 'Final gain after the denoiser'))
    for ax, (c, title) in zip(fig.subplots(1, 2), panels):
        ax.scatter(means['sigma_before_hu'], means[c], s=60, color='#257de0', edgecolor='white', lw=1.5, zorder=3)
        x, y = means['sigma_before_hu'].to_numpy(), means[c].to_numpy()
        xr, yr, placed = np.ptp(x), np.ptp(y), []
        for i in np.argsort(y):
            near = (np.abs(x - x[i]) < 0.15 * xr) & (np.abs(y - y[i]) < 0.12 * yr)
            lx, ly = x[near].max() + 0.03 * xr, y[i]
            for px, py in placed:
                if abs(px - lx) < 0.2 * xr and ly - py < 0.045 * yr:
                    ly = py + 0.045 * yr
            placed.append((lx, ly))
            ax.annotate(means['before_den'][i], (x[i], y[i]), xytext=(lx, ly), fontsize=8.5, color='#191919',
                        va='center', arrowprops=dict(arrowstyle='-', color='#9c9c9c', lw=0.7, shrinkA=1, shrinkB=4))
        ax.set(title=title, xlabel='noise level before the denoiser (HU)', ylabel='gain')
        ax.margins(x=0.14, y=0.08)
        ax.grid(color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Each point is the tool applied before the denoiser (mean over patients)')
    fig.savefig(path, dpi=150)

def load_done(path: Path, n_chains: int) -> pd.DataFrame | None:
    if not path.exists():
        return None
    d = pd.read_csv(path, dtype={'patient_id': str}, keep_default_na=False, na_values=['nan', 'NaN'], on_bad_lines='skip')
    d[VALUES] = d[VALUES].apply(pd.to_numeric, errors='coerce')
    d = d[d[VALUES].drop(columns='sigma_hu').notna().all(axis=1)].drop_duplicates([*KEYS, 'chain'])
    d = d[d.groupby(KEYS)['chain'].transform('size') == n_chains]
    tmp = path.with_suffix('.tmp')
    d.to_csv(tmp, index=False, na_rep='nan')
    os.replace(tmp, path)

    return d

def main(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text())
    reward = config['env_config']['reward']
    if not all(reward.get(f'w_{k}', 1.0) for k in TERMS):
        raise ValueError('w_mse, w_ssim and w_gms must all be above 0 for this analysis')
    ablation = [tuple(parse_chain(c)) for c in args.chains]
    if any(len(c) < 2 for c in ablation):
        raise ValueError('every chain in --chains needs at least 2 tools')
    wanted = [(a,) for a in TOOLS] + [(a, b) for a in TOOLS for b in TOOLS]
    wanted += [c for full in ablation for c in (full, *(full[:i] + full[i + 1:] for i in range(len(full))))]
    tree = build_tree(wanted)
    count = lambda t: 1 + sum(count(s) for s in t.values())
    n_chains = count(tree)

    run_name = 'all' if args.slices_per_patient <= 0 else f'n{args.slices_per_patient}'
    if args.comment:
        run_name += f'_{args.comment}'
    run_dir = Path(args.output_dir) / run_name
    device, amp, gpus = setup_run(args, run_dir, config)
    settings = {'config': config, 'chains': [SEP.join(c) for c in ablation], 'seed': args.seed,
                'slices_per_patient': args.slices_per_patient}
    cfg_path, raw_path = run_dir / 'settings.json', run_dir / 'chains_per_slice.csv'
    if raw_path.exists() and cfg_path.exists() and json.loads(cfg_path.read_text()) != settings:
        raise ValueError(f'{run_dir} was made with different settings, use --comment to start a separate run')
    cfg_path.write_text(json.dumps(settings, indent=1))

    dataset = test_dataset(config, args)
    idx = pick_slices(dataset, args.slices_per_patient)
    done = load_done(raw_path, n_chains)
    seen = set() if done is None else set(zip(done['patient_id'], done['slice_idx'].astype(int)))
    todo = [i for i in idx if (dataset.pids[dataset.index[i][0]], dataset.index[i][1]) not in seen]
    log.info('run=%s device=%s test slices=%d, to do=%d, chains per slice=%d', run_name, device, len(idx), len(todo),
             n_chains - 1)

    if todo:
        env = build_env(config, device, amp, gpus)
        for b in tqdm(make_loader(dataset, todo, config, args), desc='[Q3]', unit='batch', dynamic_ncols=True):
            env.reset(b)
            out = {}
            run_tree(env, env.x0, tree, (), out)
            rows = [{'patient_id': pid, 'slice_idx': z, 'chain': SEP.join(c), **{k: v[i] for k, v in q.items()}}
                    for i, (pid, z) in enumerate(zip(b['patient_id'], b['slice_idx'].tolist())) for c, q in out.items()]
            pd.DataFrame(rows).to_csv(raw_path, mode='a', header=not raw_path.exists(), index=False, na_rep='nan')

    raw = load_done(raw_path, n_chains)
    tab = {k: raw.pivot(index=KEYS, columns='chain', values=k).astype(float) for k in VALUES}
    singles = analyse_singles(tab)
    pairs, pair_patients = analyse_pairs(tab, singles)
    order, removal = analyse_order(tab), analyse_removal(tab, ablation)
    noise_slices, noise, corr = analyse_noise(tab)
    for name, d in (('single_tools', singles), ('pairs', pairs), ('pairs_S_per_patient', pair_patients),
                    ('order_effect', order), ('remove_one_tool', removal), ('noise_before_denoiser', noise),
                    ('noise_before_denoiser_per_slice', noise_slices)):
        d.to_csv(run_dir / f'{name}.csv', index=False)
    save_heatmaps(run_dir / 'pair_heatmaps.png', pairs)
    save_noise_plot(run_dir / 'noise_before_denoiser.png', noise)
    counts = pairs['verdict'].value_counts().to_dict()
    (run_dir / 'summary.json').write_text(json.dumps({'n_slices': len(tab['gain']), 'pair_verdicts': counts,
                                                      'spearman': corr}, indent=1))

    show = ['first', 'second', 'gain', 'S', 'S_ci_low', 'S_ci_high', 'patients_positive', 'verdict']
    ranked = pairs.sort_values('S', ascending=False)[show].round(4)
    log.info('tools alone:\n%s', singles.round(4).to_string(index=False))
    log.info('pair verdicts: %s', counts)
    log.info('most supportive pairs:\n%s', ranked.head(10).to_string(index=False))
    log.info('most suppressive pairs:\n%s', ranked.tail(10).to_string(index=False))
    log.info('best pairs by final gain:\n%s', ranked.sort_values('gain', ascending=False).head(10).to_string(index=False))
    log.info('largest order effects:\n%s', order.head(10).round(4).to_string(index=False))
    log.info('remove one tool:\n%s', removal[['chain', 'removed', 'contribution', 'ci_low', 'ci_high',
                                             'patients_positive', 'verdict']].round(4).to_string(index=False))
    log.info('noise before the denoiser:\n%s', noise.round(4).to_string(index=False))
    log.info('spearman: %s', corr)
    log.info('saved to %s', run_dir)

if __name__ == '__main__':
    parser = base_parser('Q3: do the tools support or suppress each other on the test set',
                         './results/ResearchQuestions/Q3', 20)
    parser.add_argument('--chains', type=str, nargs='+', default=['den_half,tv,den', 'jbf_light,zblend_light,tv,den'],
                        help='chains for the remove-one-tool test, tools separated by commas')

    with logging_redirect_tqdm():
        main(parser.parse_args())
