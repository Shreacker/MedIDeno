import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'demo' / 'space')]

from Q2 import grade
from data_utils.ChestLDCT import get_loader
from inference import Engine
from main import rollout
from policynet.actions import ACTION_IDS
from torch.utils.data import default_collate

def last(events) -> dict:
    return [e for e in events][-1]

@torch.no_grad()
def main(args: argparse.Namespace) -> None:
    engine = Engine(ROOT / 'demo' / 'build' / 'assets', args.device)
    config = json.loads((ROOT / 'results/PPO_ep100_bs16_patOff/config.json').read_text())
    ds = get_loader(split='test', num_workers=0, data_root=ROOT / config['data_root'],
                    cache_dir=ROOT / config['cache_dir'], n_slices=config['n_slices'], body_mask=True).dataset
    ok = True
    for i in np.linspace(0, len(ds) - 1, args.n + 2).astype(int)[1:-1]:
        item, (p, z) = ds[i], ds.index[i]
        low = ds._volumes(p)[0]
        hu = np.asarray(low[np.clip(np.arange(z - 3, z + 4), 0, len(low) - 1)])
        env = engine.make_env()
        traj, _ = rollout(env, engine.policy, default_collate([item]), engine.amp, greedy=True)
        ref_actions = [ACTION_IDS[s['a'].item()] for s in traj]
        ref_scores = grade(engine.grader, torch.cat([env.x0, env.x]), env.rmask, engine.config['grader'],
                           engine.amp).cpu().numpy()
        ref_image = env.x[0, 0].cpu().numpy()
        for name, body in (('same mask', item['body'][0].numpy()), ('demo mask', None)):
            r = last(engine.run(hu, body))
            scores = np.array([list(r['before'].values()), list(r['after'].values())])
            d_img, d_score = np.abs(r['image'] - ref_image).max(), np.abs(scores - ref_scores).max()
            same = r['actions'] == ref_actions and d_img < 1e-5 and d_score < 1e-5
            ok &= same or name == 'demo mask'
            print(f'{ds.pids[p]} z{z} {name}: {"match" if same else "differs"} actions={r["actions"]} '
                  f'ref={ref_actions} image={d_img:.2g} score={d_score:.2g}', flush=True)
    print('torch', torch.__version__, 'PASS' if ok else 'FAIL')
    sys.exit(not ok)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare the demo inference with the project pipeline')
    parser.add_argument('--n', type=int, default=2)
    parser.add_argument('--device', type=str, default='cpu')
    main(parser.parse_args())
