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
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from data_utils.ChestLDCT import get_loader
from utils.utilities import *
from policynet.augment import augment_centre

log = logging.getLogger('base-denoiser')
CSV_FIELDS = ['epoch', 'lr', 'train_loss', 'time_s',
              'grad_norm_mean', 'grad_norm_max', 'loss_scale', 'skipped_steps', 'gpu_mem_gb',
              'val_loss', 'val_psnr', 'val_ssim', 'val_rmse_hu',
              'val_ldct_psnr', 'val_ldct_ssim', 'val_ldct_rmse_hu',
              'val_aug_psnr', 'val_aug_ssim', 'val_aug_rmse_hu', 'val_aug_ldct_psnr', 'val_robust_psnr',
###
              'val_aug_loss', 'val_aug_ldct_ssim', 'val_aug_ldct_rmse_hu']

@torch.no_grad()
def evaluate(model, loader, device, amp: bool, w, loss: str, desc: str='eval', rows: list | None=None, augment=None) -> dict:
    model.eval()
    sums, n = {}, 0
    
    pbar = tqdm(loader, desc=desc, unit='batch', leave=False, dynamic_ncols=True)
    for b in pbar:
        x = b['input'].to(device, non_blocking=True)
        y = b['target'].to(device, non_blocking=True)
        m = b['mask'].to(device, non_blocking=True)

        if augment is not None:
            x = augment(x, m)
    
        with torch.autocast(device.type, enabled=amp):
            p = model(x)
        c = x.shape[1] // 2

        d = p.float() - y
        sums['loss'] = sums.get('loss', 0.0) + masked_mean(d.abs() if loss == 'l1' else d.pow(2), m).sum().item()
        table = {}
        for prefix, out in (('', p.float()), ('ldct_', x[:, c:c + 1])):
            for k, v in image_metrics(out, y, m, w).items():
                sums[prefix + k] = sums.get(prefix + k, 0.0) + v.sum().item()
                table[prefix + k] = v.tolist()
            if rows is not None:
                table.update({prefix + k: v.tolist() for k, v in detail_metrics(out, y, m, w).items()})
        if rows is not None:
            for i, (pid, z) in enumerate(zip(b['patient_id'], b['slice_idx'].tolist())):
                rows.append({'patient_id': pid, 'slice_idx': z, **{k: v[i] for k, v in table.items()}})
        n += x.shape[0]
    
        pbar.set_postfix(psnr=f"{sums['psnr'] / n:.3f}", ssim=f"{sums['ssim'] / n:.4f}")
    
    return {k: v / max(n, 1) for k, v in sums.items()}

def eval_loader(loader: DataLoader, max_items: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = loader.dataset
    if max_items and len(ds) > max_items:
        ds = Subset(ds, np.linspace(0, len(ds) - 1, max_items).round().astype(int).tolist())
    
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)

@torch.no_grad()
def save_test_images(model, dataset, rows: list[dict], device, amp: bool, out_dir: Path) -> None:
    model.eval()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    by_patient = {}
    for i, r in enumerate(rows):
        by_patient.setdefault(r['patient_id'], []).append(i)
    for pid, idx in tqdm(by_patient.items(), desc='[test images]', unit='patient', leave=False, dynamic_ncols=True):
        for kind, i in (('middle', idx[len(idx) // 2]), ('worst', min(idx, key=lambda j: rows[j]['psnr']))):
            b, r = dataset[i], rows[i]
            x = b['input'][None].to(device)
            with torch.autocast(device.type, enabled=amp):
                p = model(x)
            save_slice_png(out_dir / f"{pid}_{kind}_z{r['slice_idx']:04d}.png", x[:, x.shape[1] // 2], p, b['target'],
                           f"{pid} slice {r['slice_idx']} ({kind}): PSNR {r['ldct_psnr']:.2f} -> {r['psnr']:.2f} dB, "
                           f"SSIM {r['ldct_ssim']:.4f} -> {r['ssim']:.4f}")

def run_test(model, common: dict, args, config: dict, device, amp: bool, w, out_path: Path) -> dict:
    test_loader = eval_loader(get_loader(split='test', num_workers=0, **common),
                              0, config['val_batch_size'], args.num_workers)
    run_dir = out_path.parent
    check_split(common['cache_dir'], run_dir)
    rows = []
    test = evaluate(model, test_loader, device, amp, w, config['loss'], desc='[test]', rows=rows)
    patients = save_test_tables(rows, run_dir).drop(columns='n_slices')
    out_path.write_text(json.dumps({
        **test,
        'patient_mean': patients.mean().to_dict(),
        'patient_std': patients.std().to_dict()
    }, indent=1))
    log.info('test (%d slices) | %s', len(test_loader.dataset), ' '.join(f'{k}={v:.4g}' for k, v in test.items()))
    save_test_images(model, test_loader.dataset, rows, device, amp, run_dir / 'test_images')
    log.info('test tables and images saved to %s', run_dir)
    
    return test

def load_weights(model, path) -> None:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck)

def main(args: argparse.Namespace) -> None:

    # Load base denoiser configurations
    with open(args.config, 'r') as f:
        config = json.loads(f.read())

    if not 1 <= args.accum_steps <= config['batch_size']:
        raise ValueError(f"--accum_steps must be between 1 and batch_size ({config['batch_size']}), got {args.accum_steps}")

    model_config = config['model_config']
    optim_config = config['optim_config']

    output_dir = Path(args.output_dir)
    run_name = f"{Path(args.config).stem}_ep{config['epochs']}_bs{config['batch_size']}"
    if args.comment:
        run_name = run_name + f'_{args.comment}'
    run_dir = output_dir / run_name
    ckpt_dir = run_dir / 'weights'
    eval_score_path = run_dir / config['eval_output']
    for path in [run_dir, ckpt_dir]:
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as e:
            print(f'Error creating directory {path}: {e}')
    best_path, last_path = ckpt_dir / f'{run_name}_best.pt', ckpt_dir / f'{run_name}_last.pt'
    robust_path = ckpt_dir / f'{run_name}_best_robust.pt'
    aug = args.aug_prob > 0
    eval_path = best_path if best_path.exists() else Path(config['model_path'])
    if args.eval and not eval_path.exists():
        raise FileNotFoundError(f'--eval: neither {best_path} nor {eval_path} exists')
    if args.resume and not args.eval and not last_path.exists():
        raise FileNotFoundError(f'--resume: {last_path} does not exist')

    setup_logging(run_dir)
    if not args.eval:
        (run_dir / 'args.json').write_text(json.dumps(vars(args), indent=1))
        (run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    seed = args.seed
    set_seed(args.seed)

    # Device setup
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = args.amp and device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    gpus = select_gpus(device, args.n_gpus)
    log.info('run=%s device=%s gpus=%s amp=%s', run_name, device,
             [torch.cuda.get_device_name(i) for i in gpus], amp)
    log_launch(run_dir, 'eval' if args.eval else 'resume' if args.resume else 'train', args, config, gpus)

    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / Path(args.config).stem / 'cache_2p5d'
    log.info('cache=%s', cache_dir)
    common = dict(data_root=config['data_root'], cache_dir=cache_dir, n_slices=config['n_slices'], seed=seed)

    print('--Base 2.5D Denoiser params count--')
    model = get_model(model_config, device, n_slices=config['n_slices'])
    net = torch.nn.DataParallel(model, device_ids=gpus) if len(gpus) > 1 else model
    w = gaussian_window(device=device)

    if args.eval:
        load_weights(model, eval_path)
        log.info('evaluating %s', eval_path)
        run_test(net, common, args, config, device, amp, w, eval_score_path)
        return

    train_loader = get_loader(split='train', batch_size=config['batch_size'], num_workers=args.num_workers,
                              patch_size=config['patch_size'], **common)
    val_loader = eval_loader(get_loader(split='val', num_workers=0, **common),
                             args.val_max_slices, config['val_batch_size'], args.num_workers)

    if args.resume:
        check_split(cache_dir, run_dir)
    shutil.copyfile(cache_dir / 'splits.json', run_dir / 'splits.json')
    log.info('train batches/epoch=%d, val slices=%d', len(train_loader), len(val_loader.dataset))

    opt, sched = create_optimizer(model, optim_config, config['epochs'], config['warmup_epochs'], len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    # Resume training
    start, best, stale = 1, -math.inf, 0
    best_robust = -math.inf
    ###
    resumed_row = None
    patience = config.get('max_patience', 10)
    if args.resume:
        ck = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])

        if ck['scaler']:
            scaler.load_state_dict(ck['scaler'])
        set_rng_state(ck.get('rng'))
        start, best = ck['epoch'] + 1, ck['best_psnr']
        stale = restore_stale(ck, best_path, args.val_every)
        best_robust = ck.get('best_robust', -math.inf)
        if aug and 'best_robust' not in ck:
            stale = 0
            log.info('augmentation starts at epoch %d, early stopping now follows val_robust_psnr', start)

        log.info('resumed from %s at epoch %d (best val PSNR %.3f, no improvement %d/%d)',
                 last_path, ck['epoch'], best, stale, patience)
        ###
        resumed_row = ck.get('metrics')
        del ck

    csv_path = run_dir / 'metrics.csv'
    prepare_metrics_csv(csv_path, CSV_FIELDS, start, args.resume)
    ###
    if resumed_row and int(resumed_row.get('epoch', 0)) == start - 1:
        with csv_path.open(newline='') as f:
            logged = {int(r['epoch']) for r in csv.DictReader(f)}
        if start - 1 not in logged:
            with csv_path.open('a', newline='') as f:
                csv.DictWriter(f, CSV_FIELDS, restval='', extrasaction='ignore').writerow(resumed_row)
            log.info('recovered missing metrics.csv row for epoch %d from %s', start - 1, last_path)

    def denoise_fn(inp):
        with torch.autocast(device.type, enabled=amp):
            return net(inp)

    def make_aug(gen=None):
        return lambda xb, mb: augment_centre(xb, mb, args.aug_prob, args.aug_max_tools, args.aug_self_prob,
                                             denoise_fn, gen)

    train_aug = make_aug()

    # Training
    for epoch in range(start, config['epochs'] + 1):
        if patience > 0 and stale >= patience:
            log.info('early stopping after epoch %d: no val PSNR improvement in %d validations (best %.3f)',
                     epoch - 1, stale, best)
            break
        net.train()
        t0, running = time.time(), 0.0
        grad_norms, skipped = [], 0
        for i in gpus:
            torch.cuda.reset_peak_memory_stats(i)
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config['epochs']} [train]', unit='batch', dynamic_ncols=True)
        for it, b in enumerate(pbar, 1):
            x = b['input'].to(device, non_blocking=True)
            y = b['target'].to(device, non_blocking=True)
            m = b['mask'].to(device, non_blocking=True)

            if aug:
                x = train_aug(x, m)

            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for xc, yc, mc in zip(x.chunk(args.accum_steps), y.chunk(args.accum_steps), m.chunk(args.accum_steps)):
                with torch.autocast(device.type, enabled=amp):
                    p = net(xc)
                loss = masked_loss(p.float(), yc, mc, config['loss']) * (xc.shape[0] / x.shape[0])
                scaler.scale(loss).backward()
                batch_loss += loss.item()

            scaler.unscale_(opt)
            clip = optim_config['grad_clip'] if optim_config['grad_clip'] > 0 else math.inf
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
            if not math.isfinite(batch_loss) or not (amp or math.isfinite(grad_norm)):
                log.error('non-finite loss or gradient at epoch %d batch %d (loss=%s, grad_norm=%s, slices=%s)',
                          epoch, it, batch_loss, grad_norm, list(zip(b['patient_id'], b['slice_idx'].tolist())))
                raise FloatingPointError(f'training diverged at epoch {epoch} batch {it}, see train.log')
            if math.isfinite(grad_norm):
                grad_norms.append(grad_norm)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += scaler.get_scale() < scale
            sched.step()

            running += batch_loss
            pbar.set_postfix(loss=f'{running / it:.5f}', lr=f"{opt.param_groups[0]['lr']:.2e}")
            if args.log_every and it % args.log_every == 0:
                log.info('epoch %d [%d/%d] loss=%.5f lr=%.2e',
                         epoch, it, len(train_loader), running / it, opt.param_groups[0]['lr'])

        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'],
               'train_loss': running / max(len(train_loader), 1), 'time_s': time.time() - t0,
               'grad_norm_mean': float(np.mean(grad_norms)) if grad_norms else math.nan,
               'grad_norm_max': max(grad_norms, default=math.nan),
               'loss_scale': scaler.get_scale(), 'skipped_steps': skipped}

        if epoch % args.val_every == 0 or epoch == config['epochs']:
            val = evaluate(net, val_loader, device, amp, w, config['loss'], desc=f'Epoch {epoch}/{config['epochs']} [val]')
            row.update({f'val_{k}': v for k, v in val.items()})

            if not math.isfinite(row['val_loss']):
                raise FloatingPointError(f'non-finite validation loss at epoch {epoch}')
            if aug:
                val_aug = evaluate(net, val_loader, device, amp, w, config['loss'],
                                   desc=f'Epoch {epoch}/{config['epochs']} [val aug]',
                                   augment=make_aug(torch.Generator().manual_seed(seed)))
                row.update({f'val_aug_{k}': v for k, v in val_aug.items()})
                row['val_robust_psnr'] = (row['val_psnr'] + row['val_aug_psnr']) / 2
            if row['val_psnr'] > best:
                best = row['val_psnr']
                if not aug:
                    stale = 0
                save_ckpt(best_path, model, opt, sched, scaler, epoch, best, stale, args, row,
                          {'best_robust': best_robust})
                log.info('new best val PSNR %.3f -> %s', best, best_path)
            elif not aug:
                stale += 1
                log.info('no improvement %d/%d (best val PSNR %.3f)', stale, patience, best)
            
            if aug and row['val_robust_psnr'] > best_robust:
                best_robust, stale = row['val_robust_psnr'], 0
                save_ckpt(robust_path, model, opt, sched, scaler, epoch, best, stale, args, row,
                          {'best_robust': best_robust})
                log.info('new best val robust PSNR %.3f -> %s', best_robust, robust_path)
            elif aug:
                stale += 1
                log.info('no robust improvement %d/%d (best val robust PSNR %.3f)', stale, patience, best_robust)

        row['gpu_mem_gb'] = max((torch.cuda.max_memory_allocated(i) for i in gpus), default=0) / 1024**3
        save_ckpt(last_path, model, opt, sched, scaler, epoch, best, stale, args, row, {'best_robust': best_robust})

        with csv_path.open('a', newline='') as f:
            ###
            csv.DictWriter(f, CSV_FIELDS, restval='', extrasaction='ignore').writerow(row)
        log.info('epoch %d | %s', epoch, ' '.join(f'{k}={v:.4g}' for k, v in row.items() if k != 'epoch'))

    if aug and robust_path.exists():
        load_weights(model, robust_path)
    elif best_path.exists():
        load_weights(model, best_path)
    run_test(net, common, args, config, device, amp, w, eval_score_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Low-dose CT scans 2.5D Base Denoiser')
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
    parser.add_argument('--val_max_slices',
                        type=int,
                        default=200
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
    parser.add_argument('--accum_steps',
                        type=int,
                        default=1,
                        help='split each batch into this many chunks to save GPU memory (default: 1)'
                    )
    parser.add_argument('--output_dir',
                        dest='output_dir',
                        type=str,
                        help='output directory for results',
                        default='./results'
                    )
    parser.add_argument('--resume',
                        action='store_true',
                        help='when this flag is given, resumes from <output_dir>/<run_name>/weights/<run_name>_last.pt'
                    )
    parser.add_argument('--eval',
                        action='store_true',
                        default=None,
                        help='when this flag is given, evaluates <run_name>_best.pt (or model_path in config) and exit'
                    )
    parser.add_argument('--aug_prob',
                        type=float,
                        default=0.0,
                        help='probability that a training sample gets its centre slice processed by random RL tools (default: 0, off)'
                    )
    parser.add_argument('--aug_self_prob',
                        type=float,
                        default=0.3,
                        help='probability that an augmented centre slice is first replaced by the denoiser output (default: 0.3)'
                    )
    parser.add_argument('--aug_max_tools',
                        type=int,
                        default=2,
                        help='maximum number of tools chained in one augmentation (default: 2)'
                    )
    parser.add_argument('--comment',
                        type=str,
                        default=None,
                        help='comment to describe the saved model'
                    )
    
    with logging_redirect_tqdm():
        main(parser.parse_args())
