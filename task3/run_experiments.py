"""
Runs the four inference-only experiments with the released TransMorph weights (no training / fine-tuning).

    oasis      Task 2  OASIS-pretrained model on OASIS  (Learn2Reg Task 03 validation pairs, inter-patient)
    ixi        Task 2  IXI-pretrained model on IXI      (atlas-to-patient, test set)
    oasis2ixi  Task 3  OASIS-pretrained model on IXI    (IXI protocol: atlas -> subject)
    ixi2oasis  Task 3  IXI-pretrained model on OASIS    (OASIS protocol: subject i -> subject i+1)

Usage (from the repository root, inside the virtual environment):
    python task3/run_experiments.py                    # all four
    python task3/run_experiments.py --only oasis2ixi ixi2oasis
    python task3/run_experiments.py --smoke            # 1 case per experiment, written to results_smoke/
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = os.path.join(ROOT, 'third_party', 'TransMorph')
OASIS_DATA = os.path.join(ROOT, 'data', 'OASIS_L2R_2021_task03', 'Test')      # 19 validation pairs with labels
IXI_DATA = os.path.join(ROOT, 'data', 'IXI_data', 'Test')                     # 115 test subjects
IXI_ATLAS = os.path.join(ROOT, 'data', 'IXI_data', 'atlas.pkl')
W_OASIS = os.path.join(ROOT, 'weights', 'TransMorph_Validation_dsc0.857.pth.tar')
W_IXI = os.path.join(ROOT, 'weights', 'TransMorph_Validation_dsc0.744.pth.tar')

EXPERIMENTS = {
    'oasis': dict(dataset='oasis', model_code='oasis', weights=W_OASIS),
    'ixi': dict(dataset='ixi', model_code='ixi', weights=W_IXI),
    'oasis2ixi': dict(dataset='ixi', model_code='oasis', weights=W_OASIS),
    'ixi2oasis': dict(dataset='oasis', model_code='ixi', weights=W_IXI),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    ap.add_argument('--smoke', action='store_true', help='one case per experiment, HD95 skipped')
    ap.add_argument('--force', action='store_true', help='rerun even if summary.json already exists')
    args = ap.parse_args()

    results = os.path.join(ROOT, 'task3', 'results_smoke' if args.smoke else 'results')
    for p in [REPO, OASIS_DATA, IXI_DATA, IXI_ATLAS, W_OASIS, W_IXI]:
        assert os.path.exists(p), f'missing: {p}'

    for name in args.only:
        e = EXPERIMENTS[name]
        out = os.path.join(results, name)
        if os.path.exists(os.path.join(out, 'summary.json')) and not args.force:
            print(f'[skip] {name}: {out}\\summary.json exists (use --force to rerun)')
            continue
        cmd = [sys.executable, os.path.join(ROOT, 'task3', 'tm_eval.py'),
               '--dataset', e['dataset'], '--model_code', e['model_code'], '--repo', REPO,
               '--data_dir', OASIS_DATA if e['dataset'] == 'oasis' else IXI_DATA,
               '--weights', e['weights'], '--config', 'TransMorph', '--out_dir', out]
        if e['dataset'] == 'ixi':
            cmd += ['--atlas', IXI_ATLAS]
        if args.smoke:
            cmd += ['--max_cases', '1', '--no_hd95']
        print(f'\n=== {name}: {e["model_code"]}-pretrained model on {e["dataset"]} data ===', flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, 'PYTHONWARNINGS': 'ignore'})


if __name__ == '__main__':
    main()
