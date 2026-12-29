import argparse
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODULES = ['data_utils/__init__.py', 'data_utils/ChestLDCT.py', 'data_utils/IQACandidates.py', 'models/__init__.py',
           'models/iqa.py', 'models/resunet.py', 'policynet/__init__.py', 'policynet/actions.py',
           'policynet/candidates.py', 'policynet/env.py', 'policynet/operators.py', 'policynet/policy.py',
           'utils/__init__.py', 'utils/utilities.py']

def main(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    space, assets = out / 'space', out / 'assets'
    for d in (space, assets):
        d.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / 'demo' / 'space').iterdir():
        if f.is_file():
            shutil.copyfile(f, space / f.name)
    for m in MODULES:
        (space / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / m, space / m)

    ppo_dir, grader_ckpt = ROOT / args.ppo_dir, ROOT / args.grader_ckpt
    ppo = json.loads((ppo_dir / 'config.json').read_text())
    grader = json.loads((grader_ckpt.parent.parent / 'config.json').read_text())
    denoiser = json.loads((ROOT / ppo['denoiser_config']).read_text())
    sources = {'policy': (ppo_dir / 'weights' / f'{ppo_dir.name}_best.pt', 'policy'),
               'denoiser': (ROOT / ppo['denoiser_ckpt'], 'model'),
               'grader': (grader_ckpt, 'model')}
    for name, (path, key) in sources.items():
        ck = torch.load(path, map_location='cpu', weights_only=False)
        torch.save({'model': ck[key]}, assets / f'{name}.pt')
    (assets / 'config.json').write_text(json.dumps({
        'n_slices': ppo['n_slices'],
        'env_config': ppo['env_config'],
        'policy_config': ppo['policy_config'],
        'grader': {k: grader[k] for k in ('model_config', 'bbox_margin', 'crop_size')},
    }, indent=1))
    (assets / 'denoiser.json').write_text(json.dumps({k: denoiser[k] for k in ('model_config', 'n_slices')}, indent=1))
    print(f'space: {space}\nassets: {assets} ({sum(f.stat().st_size for f in assets.iterdir()) / 1e6:.1f} MB)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect the Space code and slim weights')
    parser.add_argument('--ppo_dir', type=str, default='results/PPO_ep100_bs16_patOff')
    parser.add_argument('--grader_ckpt', type=str,
                        default='results/Grader_ep100_bs16/weights/Grader.kaggle_ep100_bs16_kaggle_best.pt')
    parser.add_argument('--output_dir', type=str, default=str(ROOT / 'demo' / 'build'))
    main(parser.parse_args())
