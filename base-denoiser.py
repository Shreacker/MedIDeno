import os, sys
os.makedirs('./results', exist_ok=True)

import argparse
import csv
import json
import math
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

log = logging.getLogger('base-denoiser')
CSV_FIELDS = ['epoch', 'lr', 'train_loss', 'time_s',
              'val_psnr', 'val_ssim', 'val_rmse_hu',
              'val_ldct_psnr', 'val_ldct_ssim', 'val_ldct_rmse_hu']

###
@torch.no_grad()
def evaluate(model, loader, device, amp: bool, w, desc: str='eval') -> dict:
    model.eval()
    sums, n = {}, 0
    
    pbar = tqdm(loader, desc=desc, unit='batch', leave=False, dynamic_ncols=True)
    for b in pbar:
        x = b['input'].to(device, non_blocking=True)
        y = b['target'].to(device, non_blocking=True)
        m = b['mask'].to(device, non_blocking=True)
    
        with torch.autocast(device.type, enabled=amp):
            p = model(x)
        c = x.shape[1] // 2
    
        for prefix, out in (('', p.float()), ('ldct_', x[:, c:c + 1])):
            for k, v in image_metrics(out, y, m, w).items():
                sums[prefix + k] = sums.get(prefix + k, 0.0) + v.sum().item()
        n += x.shape[0]
    
        pbar.set_postfix(psnr=f"{sums['psnr'] / n:.3f}", ssim=f"{sums['ssim'] / n:.4f}")
    
    return {k: v / max(n, 1) for k, v in sums.items()}

def eval_loader(loader: DataLoader, max_items: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = loader.dataset
    if max_items and len(ds) > max_items:
        ds = Subset(ds, np.linspace(0, len(ds) - 1, max_items).round().astype(int).tolist())
    
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)

def run_test(model, common: dict, args, config: dict, device, amp: bool, w, out_path: Path) -> dict:
    test_loader = eval_loader(get_loader(split='test', num_workers=0, **common),
                              0, config['val_batch_size'], args.num_workers)
    test = evaluate(model, test_loader, device, amp, w, desc='[test]')
    out_path.write_text(json.dumps(test, indent=1))
    log.info('test (%d slices) | %s', len(test_loader.dataset), ' '.join(f'{k}={v:.4g}' for k, v in test.items()))
    return test

def load_weights(model, path, device) -> None:
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck)

def main(args: argparse.Namespace) -> None:

    # Load base denoiser configurations
    with open(args.config, 'r') as f:
        config = json.loads(f.read())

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

    setup_logging(run_dir)
    (run_dir / 'args.json').write_text(json.dumps(vars(args), indent=1))
    (run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    seed = args.seed
    set_seed(args.seed)

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = args.amp and device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    log.info('run=%s device=%s amp=%s', run_name, device, amp)
    ###
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / Path(args.config).stem / 'cache_2p5d'
    log.info('cache=%s', cache_dir)
    common = dict(data_root=config['data_root'], cache_dir=cache_dir, n_slices=config['n_slices'], seed=seed)

    print('--Base 2.5D Denoiser params count--')
    model = get_model(model_config, device, n_slices=config['n_slices'])
    w = gaussian_window(device=device)

    if args.eval:
        ckpt = args.resume or config['model_path']
        load_weights(model, ckpt, device)
        log.info('evaluating %s', ckpt)
        run_test(model, common, args, config, device, amp, w, eval_score_path)
        return

    train_loader = get_loader(split='train', batch_size=config['batch_size'], num_workers=args.num_workers,
                              patch_size=config['patch_size'], **common)
    val_loader = eval_loader(get_loader(split='val', num_workers=0, **common),
                             args.val_max_slices, config['val_batch_size'], args.num_workers)
    log.info('train batches/epoch=%d, val slices=%d', len(train_loader), len(val_loader.dataset))

    opt, sched = create_optimizer(model, optim_config, config['epochs'], config['warmup_epochs'], len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start, best = 1, -math.inf
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
        start, best = ck['epoch'] + 1, ck['best_psnr']
        log.info('resumed from %s at epoch %d (best val PSNR %.3f)', args.resume, ck['epoch'], best)

    csv_path = run_dir / 'metrics.csv'
    if not csv_path.exists():
        with csv_path.open('w', newline='') as f:
            csv.DictWriter(f, CSV_FIELDS).writeheader()

    # Training
    for epoch in range(start, config['epochs'] + 1):
        model.train()
        t0, running = time.time(), 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config['epochs']} [train]', unit='batch', dynamic_ncols=True)
        for it, b in enumerate(pbar, 1):
            x = b['input'].to(device, non_blocking=True)
            y = b['target'].to(device, non_blocking=True)
            m = b['mask'].to(device, non_blocking=True)
            
            with torch.autocast(device.type, enabled=amp):
                p = model(x)
            loss = masked_loss(p.float(), y, m, config['loss'])

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if optim_config['grad_clip'] > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), optim_config['grad_clip'])
            scaler.step(opt)
            scaler.update()
            sched.step()

            running += loss.item()
            pbar.set_postfix(loss=f'{running / it:.5f}', lr=f"{opt.param_groups[0]['lr']:.2e}")
            if args.log_every and it % args.log_every == 0:
                log.info('epoch %d [%d/%d] loss=%.5f lr=%.2e',
                         epoch, it, len(train_loader), running / it, opt.param_groups[0]['lr'])

        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'],
               'train_loss': running / max(len(train_loader), 1), 'time_s': time.time() - t0}

        if epoch % args.val_every == 0 or epoch == config['epochs']:
            val = evaluate(model, val_loader, device, amp, w, desc=f'Epoch {epoch}/{config['epochs']} [val]')
            row.update({f'val_{k}': v for k, v in val.items()})
            if row['val_psnr'] > best:
                best = row['val_psnr']
                save_ckpt(best_path, model, opt, sched, scaler, epoch, best, args, row)
                log.info('new best val PSNR %.3f -> %s', best, best_path)
        save_ckpt(last_path, model, opt, sched, scaler, epoch, best, args, row)

        with csv_path.open('a', newline='') as f:
            csv.DictWriter(f, CSV_FIELDS, restval='').writerow(row)
        log.info('epoch %d | %s', epoch, ' '.join(f'{k}={v:.4g}' for k, v in row.items() if k != 'epoch'))

    if best_path.exists():
        load_weights(model, best_path, device)
    run_test(model, common, args, config, device, amp, w, eval_score_path)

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
    parser.add_argument('--output_dir',
                        dest='output_dir',
                        type=str,
                        help='output directory for results',
                        default='./results'
                    )
    parser.add_argument('--resume',
                        type=str,
                        default=None
                    )
    parser.add_argument('--eval',
                        action='store_true',
                        default=None,
                        help='when this flag is given, evaluates given model and exit'
                    )
    parser.add_argument('--comment',
                        type=str,
                        default=None,
                        help='comment to describe the saved model'
                    )
    
    with logging_redirect_tqdm():
        main(parser.parse_args())
