import os, sys
os.makedirs('./results', exist_ok=True)

import argparse
import csv
import json
import math
import shutil
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from data_utils.ChestLDCT import get_loader
from data_utils.IQACandidates import build_candidates, get_iqa_loader, candidate_key, file_sha1
from utils.utilities import *
from utils.iqa_metrics import METRIC_NAMES, FourHeadScorer, IQARankingLoss, ranking_metrics
from policynet.actions import ACTIONS, SIGMA_SCALE, GUIDE_SIGMA
from policynet.candidates import CHAINS, FULL_DOSE, generate_candidates
from policynet.env import load_denoiser

log = logging.getLogger('grader')
SUMMARY = ['loss', 'huber', 'rank', 'mean_mae', 'mean_all_acc', 'mean_hard_acc', 'mean_base_acc', 'mean_hard_spearman']
CSV_FIELDS = (['epoch', 'lr', 'time_s', 'train_loss', 'train_huber', 'train_rank', 'grad_norm_mean', 'gpu_mem_gb']
              + [f'val_{k}' for k in SUMMARY] + [f'val_{n}_hard_acc' for n in METRIC_NAMES])

def candidate_groups(chains: dict) -> tuple[list[int], list[int]]:
    vals = list(chains.values())
    hard = [i for i, c in enumerate(vals) if c not in ([], FULL_DOSE)]
    base = [i for i, c in enumerate(vals) if c != FULL_DOSE and 'den' in c]

    return hard, base

def candidate_settings(config: dict) -> dict:
    ckpt = Path(config['denoiser_ckpt'])

    return {
        'denoiser_ckpt_sha1': file_sha1(ckpt),
        'chains': CHAINS,
        'actions': ACTIONS,
        'sigma_scale': SIGMA_SCALE,
        'guide_sigma': GUIDE_SIGMA,
        **{k: config[k] for k in ('n_slices', 'train_stride', 'eval_stride', 'z_margin', 'bbox_margin', 'crop_size',
                                  'lpips_net')},
        'metrics': METRIC_NAMES,
    }

def prepare_candidates(config: dict, args, common: dict, cand_dir: Path, device, amp: bool) -> None:
    splits = (('train', config['train_stride']), ('val', config['eval_stride']), ('test', config['eval_stride']))
    if not args.rebuild and all((cand_dir / f'labels_{s}.npz').exists() for s, _ in splits):
        log.info('candidates ready at %s', cand_dir)
        return
    
    root = next((p for p in (cand_dir, *cand_dir.parents) if p.exists()), Path('.'))
    if not os.access(root, os.W_OK):
        raise PermissionError(f'{cand_dir} is incomplete (or --rebuild was given) but {root} is read-only; '
                              'build the candidates on a writable disk first')
    
    cand_dir.mkdir(parents=True, exist_ok=True)
    denoiser = load_denoiser(config['denoiser_config'], config['denoiser_ckpt'], device, amp)
    scorer = FourHeadScorer(device, config['lpips_net'], config.get('lpips_dir'))
    log.info('building candidates with %s -> %s', config['denoiser_ckpt'], cand_dir)
    
    counts = {}
    for split, stride in splits:
        ds = get_loader(split=split, num_workers=0, patch_size=None, augment=False, **common).dataset
        labels = build_candidates(split, ds, cand_dir, CHAINS, FULL_DOSE, generate_candidates, denoiser, scorer,
                                  device, stride, config['z_margin'], config['bbox_margin'], config['crop_size'],
                                  config['build_batch_size'], args.num_workers, args.rebuild)
        counts[split] = int(len(np.load(labels)['names']))
    
    (cand_dir / 'build_meta.json').write_text(json.dumps({**candidate_settings(config), 'counts': counts,
                                                          'denoiser_ckpt': config['denoiser_ckpt']}, indent=1))
    shutil.copyfile(Path(common['cache_dir']) / 'splits.json', cand_dir / 'splits.json')
    del denoiser, scorer
    if device.type == 'cuda':
        torch.cuda.empty_cache()

@torch.no_grad()
def evaluate(model, loader, criterion, device, amp: bool, hard_idx, base_idx, desc: str='eval') -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    sums, n, preds, gts = {'loss': 0.0, 'huber': 0.0, 'rank': 0.0}, 0, [], []
    for x, y in tqdm(loader, desc=desc, unit='batch', leave=False, dynamic_ncols=True):
        B, M = x.shape[:2]
        x, y = x.flatten(0, 1).to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            p = model(x)
        p = p.float().view(B, M, -1)
        loss, lh, lr = criterion(p, y)
        for k, v in (('loss', loss), ('huber', lh), ('rank', lr)):
            sums[k] += v.item() * B
        n += B
        preds.append(p.cpu().numpy())
        gts.append(y.cpu().numpy())
    preds, gts = np.concatenate(preds), np.concatenate(gts)
    metrics = {k: v / max(n, 1) for k, v in sums.items()}
    metrics.update(ranking_metrics(preds, gts, hard_idx, base_idx))

    return metrics, preds, gts

def save_scatter(path: Path, preds: np.ndarray, gts: np.ndarray, names: list[str]) -> None:
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.2 * len(METRIC_NAMES), 4.2), constrained_layout=True)
    fd = [i for i, n in enumerate(names) if CHAINS[n] == FULL_DOSE]
    rest = [i for i in range(len(names)) if i not in fd]
    for k, name in enumerate(METRIC_NAMES):
        ax = fig.add_subplot(1, len(METRIC_NAMES), k + 1)
        ax.scatter(gts[:, rest, k].ravel(), preds[:, rest, k].ravel(), s=4, alpha=0.25, label='candidates')
        ax.scatter(gts[:, fd, k].ravel(), preds[:, fd, k].ravel(), s=8, alpha=0.5, color='tab:orange', label='full dose')
        ax.plot([0, 1], [0, 1], 'r--', lw=1)
        ax.set(title=name, xlabel='ground truth', ylabel='predicted', xlim=(-0.02, 1.04), ylim=(-0.02, 1.04))
        ax.grid(alpha=0.3)
    fig.axes[0].legend()
    fig.savefig(path, dpi=150)

def run_test(model, cand_dir: Path, args, config: dict, criterion, device, amp: bool, hard_idx, base_idx, run_dir: Path) -> dict:
    loader = get_iqa_loader(cand_dir, 'test', config['val_batch_size'], args.num_workers)
    test, preds, gts = evaluate(model, loader, criterion, device, amp, hard_idx, base_idx, desc='[test]')
    names = loader.dataset.candidates
    (run_dir / config['eval_output']).write_text(json.dumps(test, indent=1))
    bench = pd.DataFrame({'candidate': names,
                          **{f'{m}_true': gts[:, :, k].mean(0) for k, m in enumerate(METRIC_NAMES)},
                          **{f'{m}_pred': preds[:, :, k].mean(0) for k, m in enumerate(METRIC_NAMES)}})
    bench.to_csv(run_dir / 'test_candidate_benchmark.csv', index=False)
    np.savez(run_dir / 'test_predictions.npz', preds=preds, gts=gts, names=np.array(loader.dataset.names),
             candidates=np.array(names))
    save_scatter(run_dir / 'test_scatter.png', preds, gts, names)
    log.info('test (%d slices) | %s', len(loader.dataset), ' '.join(f'{k}={v:.4g}' for k, v in test.items()))

    return test

def main(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text())
    model_config, optim_config, loss_config = config['model_config'], config['optim_config'], config['loss_config']

    output_dir = Path(args.output_dir)
    run_name = f"{Path(args.config).stem}_ep{config['epochs']}_bs{config['batch_size']}"
    if args.comment:
        run_name += f'_{args.comment}'
    run_dir = output_dir / run_name
    ckpt_dir = run_dir / 'weights'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = ckpt_dir / f'{run_name}_best.pt', ckpt_dir / f'{run_name}_last.pt'
    if args.eval and not best_path.exists():
        raise FileNotFoundError(f'--eval: {best_path} does not exist')
    if args.resume and not args.eval and not last_path.exists():
        raise FileNotFoundError(f'--resume: {last_path} does not exist')

    setup_logging(run_dir)
    if not args.eval:
        (run_dir / 'args.json').write_text(json.dumps(vars(args), indent=1))
        (run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    set_seed(args.seed)

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = args.amp and device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    gpus = select_gpus(device, args.n_gpus)
    log.info('run=%s device=%s amp=%s', run_name, device, amp)
    log_launch(run_dir, 'build' if args.build_only else 'eval' if args.eval else 'resume' if args.resume else 'train',
               args, config, gpus)

    cache_dir = Path(args.cache_dir or config['cache_dir'])
    common = dict(data_root=config['data_root'], cache_dir=cache_dir, n_slices=config['n_slices'], seed=args.seed,
                  body_mask=True)
    cand_dir = Path(config.get('candidate_root') or output_dir / Path(args.config).stem)
    cand_dir = cand_dir / f'candidates_{candidate_key(candidate_settings(config))}'
    log.info('cache=%s candidates=%s', cache_dir, cand_dir)

    if not args.eval:
        prepare_candidates(config, args, common, cand_dir, device, amp)
    check_split(cache_dir, cand_dir)
    check_split(cache_dir, run_dir)
    shutil.copyfile(cache_dir / 'splits.json', run_dir / 'splits.json')
    if args.build_only:
        return

    print('--Stage 1B grader params count--')
    model = get_model(model_config, device)
    net = torch.nn.DataParallel(model, device_ids=gpus) if len(gpus) > 1 else model
    criterion = IQARankingLoss(**loss_config)
    hard_idx, base_idx = candidate_groups(CHAINS)

    if args.eval:
        load_weights(model, best_path)
        log.info('evaluating %s', best_path)
        run_test(net, cand_dir, args, config, criterion, device, amp, hard_idx, base_idx, run_dir)
        return

    train_loader = get_iqa_loader(cand_dir, 'train', config['batch_size'], args.num_workers, config['crop_size'], True)
    val_loader = get_iqa_loader(cand_dir, 'val', config['val_batch_size'], args.num_workers)
    log.info('train batches/epoch=%d, val slices=%d', len(train_loader), len(val_loader.dataset))

    opt, sched = create_optimizer(model, optim_config, config['epochs'], config['warmup_epochs'], len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    select = config['select_metric']

    start, best, stale = 1, -math.inf, 0
    patience = config.get('max_patience', 0)
    if args.resume:
        ck = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        if ck['scaler']:
            scaler.load_state_dict(ck['scaler'])
        set_rng_state(ck.get('rng'))
        start, best, stale = ck['epoch'] + 1, ck['best_psnr'], ck['stale']
        log.info('resumed from %s at epoch %d (best %s %.4f, no improvement %d/%d)',
                 last_path, ck['epoch'], select, best, stale, patience)
        del ck

    csv_path = run_dir / 'metrics.csv'
    prepare_metrics_csv(csv_path, CSV_FIELDS, start, args.resume)
    extra = {'select_metric': select, 'metric_names': METRIC_NAMES, 'candidate_names': list(CHAINS),
             'model_config': model_config, 'candidate_dir': str(cand_dir)}

    for epoch in range(start, config['epochs'] + 1):
        if patience > 0 and stale >= patience:
            log.info('early stopping after epoch %d: no %s improvement in %d validations (best %.4f)',
                     epoch - 1, select, stale, best)
            break
        net.train()
        t0, sums, n, grad_norms = time.time(), {'loss': 0.0, 'huber': 0.0, 'rank': 0.0}, 0, []
        for i in gpus:
            torch.cuda.reset_peak_memory_stats(i)
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config["epochs"]} [train]', unit='batch', dynamic_ncols=True)
        for it, (x, y) in enumerate(pbar, 1):
            B, M = x.shape[:2]
            x, y = x.flatten(0, 1).to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                p = net(x)
            loss, lh, lr = criterion(p.float().view(B, M, -1), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            clip = optim_config['grad_clip'] if optim_config['grad_clip'] > 0 else math.inf
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f'training diverged at epoch {epoch} batch {it}, see train.log')
            if math.isfinite(grad_norm):
                grad_norms.append(grad_norm)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in (('loss', loss), ('huber', lh), ('rank', lr)):
                sums[k] += v.item()
            n += 1
            pbar.set_postfix(loss=f"{sums['loss'] / n:.4f}", rank=f"{sums['rank'] / n:.4f}",
                             lr=f"{opt.param_groups[0]['lr']:.2e}")
            if args.log_every and it % args.log_every == 0:
                log.info('epoch %d [%d/%d] loss=%.4f rank=%.4f', epoch, it, len(train_loader),
                         sums['loss'] / n, sums['rank'] / n)

        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'], 'time_s': time.time() - t0,
               **{f'train_{k}': v / max(n, 1) for k, v in sums.items()},
               'grad_norm_mean': float(np.mean(grad_norms)) if grad_norms else math.nan}

        if epoch % args.val_every == 0 or epoch == config['epochs']:
            val, _, _ = evaluate(net, val_loader, criterion, device, amp, hard_idx, base_idx,
                                 desc=f'Epoch {epoch}/{config["epochs"]} [val]')
            row.update({f'val_{k}': v for k, v in val.items()})
            if not math.isfinite(row['val_loss']):
                raise FloatingPointError(f'non-finite validation loss at epoch {epoch}')
            if row[select] > best:
                best, stale = row[select], 0
                save_ckpt(best_path, model, opt, sched, scaler, epoch, best, stale, args, row, extra)
                log.info('new best %s %.4f -> %s', select, best, best_path)
            else:
                stale += 1
                log.info('no improvement %d/%d (best %s %.4f)', stale, patience, select, best)

        row['gpu_mem_gb'] = max((torch.cuda.max_memory_allocated(i) for i in gpus), default=0) / 1024**3
        save_ckpt(last_path, model, opt, sched, scaler, epoch, best, stale, args, row, extra)
        with csv_path.open('a', newline='') as f:
            csv.DictWriter(f, CSV_FIELDS, restval='', extrasaction='ignore').writerow(row)
        log.info('epoch %d | %s', epoch, ' '.join(f'{k}={v:.4g}' for k, v in row.items()
                                                    if k != 'epoch' and k in CSV_FIELDS))

    if best_path.exists():
        load_weights(model, best_path)
    run_test(net, cand_dir, args, config, criterion, device, amp, hard_idx, base_idx, run_dir)

def load_weights(model, path) -> None:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Low-dose CT scans Stage 1B image quality grader')
    parser.add_argument('--config',
                        dest='config',
                        type=str,
                        help='configuration file',
                        required=True
                    )
    parser.add_argument('--cache_dir',
                        type=str,
                        default=None
                    )
    parser.add_argument('--num_workers',
                        type=int,
                        default=4
                    )
    parser.add_argument('--amp',
                        action=argparse.BooleanOptionalAction,
                        default=True
                    )
    parser.add_argument('--val_every',
                        type=int,
                        default=1
                    )
    parser.add_argument('--log_every',
                        type=int,
                        default=50
                    )
    parser.add_argument('--seed',
                        type=int,
                        default=21,
                        help='random seed (default: 21)'
                    )
    parser.add_argument('--device',
                        type=str,
                        default=None
                    )
    parser.add_argument('--n_gpus',
                        type=int,
                        default=None,
                        help='number of GPUs to use (default: all available)'
                    )
    parser.add_argument('--output_dir',
                        dest='output_dir',
                        type=str,
                        help='output directory for results',
                        default='./results'
                    )
    parser.add_argument('--build_only',
                        action='store_true',
                        help='only build and score the candidate cache, then exit'
                    )
    parser.add_argument('--rebuild',
                        action='store_true',
                        help='rebuild every candidate slice even if it is already cached'
                    )
    parser.add_argument('--resume',
                        action='store_true',
                        help='when this flag is given, resumes from <output_dir>/<run_name>/weights/<run_name>_last.pt'
                    )
    parser.add_argument('--eval',
                        action='store_true',
                        default=None,
                        help='when this flag is given, evaluates <run_name>_best.pt on the test candidates and exit'
                    )
    parser.add_argument('--comment',
                        type=str,
                        default=None,
                        help='comment to describe the saved model'
                    )

    with logging_redirect_tqdm():
        main(parser.parse_args())
