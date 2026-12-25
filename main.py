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

from collections import Counter
from torch.distributions import Categorical

from policynet.env import CTDenoiseEnv, RewardConfig, load_denoiser
from policynet.actions import ACTION_NAMES, N_ACTIONS, STOP
from policynet.policy import PolicyNet

log = logging.getLogger('ct-denoiser')
CSV_FIELDS = ['epoch', 'lr', 'time_s', 'loss_pi', 'loss_v', 'entropy', 'approx_kl', 'clip_frac',
              'train_return', 'train_psnr', 'train_steps',
              'val_return', 'val_psnr', 'val_ssim', 'val_steps',
              'val_ldct_psnr', 'val_ldct_ssim', 'val_denoiser_psnr', 'val_denoiser_ssim', 'gpu_mem_gb']

def eval_loader(loader: DataLoader, max_items: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = loader.dataset
    if max_items and len(ds) > max_items:
        ds = Subset(ds, np.linspace(0, len(ds) - 1, max_items).round().astype(int).tolist())

    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)

def cycle(loader: DataLoader):
    while True:
        for b in loader:
            yield b

def policy_step(policy, obs: dict, amp: bool, greedy: bool=False):
    with torch.autocast(obs['image'].device.type, enabled=amp):
        logits, value = policy(obs['image'], obs['history'])
    dist = Categorical(logits=logits.float())
    a = logits.argmax(-1) if greedy else dist.sample()

    return a, dist.log_prob(a), value.float()

@torch.no_grad()
def rollout(env: CTDenoiseEnv, policy, batch: dict, amp: bool, greedy: bool=False) -> tuple[list[dict], dict]:
    policy.eval()
    obs, over, traj, info = env.reset(batch), False, [], {}
    while not over:
        alive = ~obs['done']
        a, logp, v = policy_step(policy, obs, amp, greedy)
        nobs, r, _, over, info = env.step(a)
        traj.append({'image': obs['image'], 'history': obs['history'], 'a': a, 'logp': logp, 'v': v, 'r': r,
                     'alive': alive})
        obs = nobs

    return traj, info

def gae(traj: list[dict], gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    T = len(traj)
    adv, last = [None] * T, torch.zeros_like(traj[0]['v'])
    for t in reversed(range(T)):
        nxt_alive = traj[t + 1]['alive'].float() if t + 1 < T else torch.zeros_like(last)
        nxt_v = traj[t + 1]['v'] * nxt_alive if t + 1 < T else torch.zeros_like(last)
        delta = traj[t]['r'] + gamma * nxt_v - traj[t]['v']
        last = delta + gamma * lam * nxt_alive * last
        adv[t] = last
    adv = torch.stack(adv)

    return adv, adv + torch.stack([s['v'] for s in traj])

def ppo_update(policy, opt, scaler, traj: list[dict], cfg: dict, amp: bool) -> dict:
    adv, ret = gae(traj, cfg['gamma'], cfg['lam'])
    alive = torch.stack([s['alive'] for s in traj]).flatten()
    flat = lambda k: torch.cat([s[k] for s in traj])[alive]
    img, hist, a, old_lp = flat('image'), flat('history'), flat('a'), flat('logp')
    adv, ret = adv.flatten()[alive], ret.flatten()[alive]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
    stats, n = Counter(), 0
    policy.train()
    for _ in range(cfg['ppo_epochs']):
        for mb in torch.randperm(len(a), device=a.device).split(cfg['minibatch']):
            with torch.autocast(img.device.type, enabled=amp):
                logits, v = policy(img[mb], hist[mb])
            dist = Categorical(logits=logits.float())
            lp = dist.log_prob(a[mb])
            ratio = torch.exp(lp - old_lp[mb])
            clipped = ratio.clamp(1 - cfg['clip'], 1 + cfg['clip'])
            loss_pi = -torch.min(ratio * adv[mb], clipped * adv[mb]).mean()
            loss_v = (ret[mb] - v.float()).pow(2).mean()
            ent = dist.entropy().mean()
            loss = loss_pi + cfg['vf_coef'] * loss_v - cfg['ent_coef'] * ent
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg['grad_clip'])
            scaler.step(opt)
            scaler.update()
            stats.update({'loss_pi': loss_pi.item(), 'loss_v': loss_v.item(), 'entropy': ent.item(),
                          'approx_kl': (old_lp[mb] - lp).mean().item(),
                          'clip_frac': ((ratio - 1).abs() > cfg['clip']).float().mean().item()})
            n += 1

    return {k: v / max(n, 1) for k, v in stats.items()}

def sequences(traj: list[dict]) -> list[str]:
    acts = torch.stack([s['a'] for s in traj], 1).tolist()
    alive = torch.stack([s['alive'] for s in traj], 1).tolist()

    return [' > '.join(ACTION_NAMES[k] for k, al in zip(row, live) if al and k != STOP) or 'stop'
            for row, live in zip(acts, alive)]

@torch.no_grad()
def evaluate_policy(env: CTDenoiseEnv, policy, loader: DataLoader, amp: bool, desc: str='eval',
                    rows: list | None=None) -> tuple[dict, Counter]:
    sums, n, seqs = Counter(), 0, Counter()
    for b in tqdm(loader, desc=desc, unit='batch', leave=False, dynamic_ncols=True):
        traj, _ = rollout(env, policy, b, amp, greedy=True)
        B = len(traj[0]['a'])
        ret = torch.stack([s['r'] for s in traj]).sum(0)
        steps = torch.stack([s['alive'] & (s['a'] != STOP) for s in traj]).sum(0).float()
        psnr, ssim = 10 * torch.log10(1.0 / env.q['mse'].clamp_min(1e-12)), env.q['ssim']
        ld_psnr, ld_ssim = 10 * torch.log10(1.0 / env.q0['mse'].clamp_min(1e-12)), env.q0['ssim']
        seq = sequences(traj)
        env.reset(b)
        env.step(torch.full((B,), 1))
        dn_psnr, dn_ssim = 10 * torch.log10(1.0 / env.q['mse'].clamp_min(1e-12)), env.q['ssim']
        vals = {'return': ret, 'psnr': psnr, 'ssim': ssim, 'steps': steps, 'ldct_psnr': ld_psnr,
                'ldct_ssim': ld_ssim, 'denoiser_psnr': dn_psnr, 'denoiser_ssim': dn_ssim}
        sums.update({k: v.sum().item() for k, v in vals.items()})
        seqs.update(seq)
        if rows is not None:
            for i, (pid, z) in enumerate(zip(b['patient_id'], b['slice_idx'].tolist())):
                rows.append({'patient_id': pid, 'slice_idx': z, 'sequence': seq[i],
                             **{k: v[i].item() for k, v in vals.items()}})
        n += B

    return {k: v / max(n, 1) for k, v in sums.items()}, seqs

def save_policy(path: Path, policy, opt, scaler, epoch: int, best: float, stale: int, args, metrics: dict) -> None:
    torch.save({'policy': policy.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
                'rng': get_rng_state(), 'epoch': epoch, 'best_return': best, 'stale': stale,
                'args': vars(args), 'metrics': metrics}, path)

def main(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text())
    env_cfg, pol_cfg, ppo_cfg = config['env_config'], config['policy_config'], config['ppo_config']

    run_name = f"{Path(args.config).stem}_ep{config['epochs']}_bs{config['batch_size']}"
    if args.comment:
        run_name += f'_{args.comment}'
    run_dir = Path(args.output_dir) / run_name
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
    log.info('run=%s device=%s gpus=%s amp=%s', run_name, device,
             [torch.cuda.get_device_name(i) for i in gpus], amp)
    log_launch(run_dir, 'eval' if args.eval else 'resume' if args.resume else 'train', args, config, gpus)

    cache_dir = Path(args.cache_dir or config['cache_dir'])
    common = dict(data_root=config['data_root'],
                  cache_dir=cache_dir,
                  n_slices=config['n_slices'],
                  seed=args.seed,
                  body_mask=True)

    denoiser = load_denoiser(config['denoiser_config'], config['denoiser_ckpt'], device, amp)
    log.info('base denoiser loaded from %s', config['denoiser_ckpt'])

    if len(gpus) > 1:
        denoiser.model = torch.nn.DataParallel(denoiser.model, device_ids=gpus)
    
    env = CTDenoiseEnv(denoiser, env_cfg['max_steps'], RewardConfig(**env_cfg['reward']), device=device)
    policy = PolicyNet(env.obs_channels, N_ACTIONS, env_cfg['max_steps'], **pol_cfg).to(device)
    net = torch.nn.DataParallel(policy, device_ids=gpus) if len(gpus) > 1 else policy
    log.info('policy params: %d', sum(p.numel() for p in policy.parameters()))

    if args.eval:
        policy.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['policy'])
        test_loader = eval_loader(get_loader(split='test', num_workers=0, **common), 0,
                                  config['val_batch_size'], args.num_workers)
        rows = []
        test, seqs = evaluate_policy(env, net, test_loader, amp, desc='[test]', rows=rows)
        
        with (run_dir / 'test_slices.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (run_dir / config['eval_output']).write_text(json.dumps({**test, 'sequences': seqs.most_common(20)}, indent=1))
        log.info('test | %s', ' '.join(f'{k}={v:.4g}' for k, v in test.items()))
        log.info('top sequences: %s', seqs.most_common(5))
        
        return

    train_loader = get_loader(split='train', batch_size=config['batch_size'], num_workers=args.num_workers,
                              patch_size=config['patch_size'], **common)
    val_loader = eval_loader(get_loader(split='val', num_workers=0, **common),
                             args.val_max_slices, config['val_batch_size'], args.num_workers)
    batches = cycle(train_loader)

    opt = torch.optim.AdamW(policy.parameters(), lr=ppo_cfg['lr'], weight_decay=ppo_cfg['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start, best, stale = 1, -math.inf, 0
    patience = config.get('max_patience', 0)
    if args.resume:
        ck = torch.load(last_path, map_location='cpu', weights_only=False)
        policy.load_state_dict(ck['policy'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        set_rng_state(ck.get('rng'))
        start, best, stale = ck['epoch'] + 1, ck['best_return'], ck['stale']
        log.info('resumed from %s at epoch %d (best val return %.4f)', last_path, ck['epoch'], best)
        del ck

    csv_path = run_dir / 'metrics.csv'
    prepare_metrics_csv(csv_path, CSV_FIELDS, start, args.resume)

    for epoch in range(start, config['epochs'] + 1):
        if patience > 0 and stale >= patience:
            log.info('early stopping after epoch %d: no val return improvement in %d validations', epoch - 1, stale)
            break
        t0, stats, tr = time.time(), Counter(), Counter()

        for i in gpus:
            torch.cuda.reset_peak_memory_stats(i)
        
        pbar = tqdm(range(config['rollouts_per_epoch']), desc=f'Epoch {epoch}/{config["epochs"]} [ppo]',
                    unit='rollout', dynamic_ncols=True)
        for it in pbar:
            traj, info = rollout(env, net, next(batches), amp)
            stats.update(ppo_update(net, opt, scaler, traj, ppo_cfg, amp))
            tr.update({'return': torch.stack([s['r'] for s in traj]).sum(0).mean().item(), 'psnr': info['psnr'],
                       'steps': torch.stack([s['alive'] & (s['a'] != STOP) for s in traj]).sum(0).float().mean().item()})
            pbar.set_postfix(ret=f"{tr['return'] / (it + 1):.4f}", psnr=f"{tr['psnr'] / (it + 1):.2f}")
            if args.log_every and (it + 1) % args.log_every == 0:
                log.info('epoch %d [%d/%d] return=%.4f psnr=%.2f steps=%.2f', epoch, it + 1,
                         config['rollouts_per_epoch'], tr['return'] / (it + 1), tr['psnr'] / (it + 1),
                         tr['steps'] / (it + 1))
        R = config['rollouts_per_epoch']
        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'], 'time_s': time.time() - t0,
               **{k: v / R for k, v in stats.items()}, **{f'train_{k}': v / R for k, v in tr.items()}}

        if epoch % args.val_every == 0 or epoch == config['epochs']:
            val, seqs = evaluate_policy(env, net, val_loader, amp, desc=f'Epoch {epoch} [val]')
            row.update({f'val_{k}': v for k, v in val.items()})
            log.info('val top sequences: %s', seqs.most_common(5))
            if row['val_return'] > best:
                best, stale = row['val_return'], 0
                save_policy(best_path, policy, opt, scaler, epoch, best, stale, args, row)
                log.info('new best val return %.4f -> %s', best, best_path)
            else:
                stale += 1
                log.info('no improvement %d/%d (best val return %.4f)', stale, patience, best)
        row['gpu_mem_gb'] = max((torch.cuda.max_memory_allocated(i) for i in gpus), default=0) / 1024**3

        save_policy(last_path, policy, opt, scaler, epoch, best, stale, args, row)
        with csv_path.open('a', newline='') as f:
            csv.DictWriter(f, CSV_FIELDS, restval='', extrasaction='ignore').writerow(row)
        log.info('epoch %d | %s', epoch, ' '.join(f'{k}={v:.4g}' for k, v in row.items() if k != 'epoch'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Low-dose CT scans Policy-based Denoiser')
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
    parser.add_argument('--comment',
                        type=str,
                        default=None,
                        help='comment to describe the saved model'
                    )
    
    with logging_redirect_tqdm():
        main(parser.parse_args())
