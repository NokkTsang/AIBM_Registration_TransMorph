"""
Qualitative figures for Task 4: moving / fixed / registered image, intensity differences, displacement magnitude,
label overlays, label-mismatch map, deformed grid and Jacobian determinant for individual cases of any of the four
experiments (oasis, ixi, oasis2ixi, ixi2oasis).

The inference is repeated for the selected cases only (a few seconds each), so that the displacement field, the
Jacobian and the folding percentage in a figure are all computed from the same full-resolution float32 field.
All intensity panels share one display window, so that panels and figures are directly comparable.

Usage (repository root, inside the virtual environment):
    python task4/render_cases.py --rank oasis2ixi                 # table of cases sorted by Dice
    python task4/render_cases.py --auto                           # best and worst Dice case of all four settings
    python task4/render_cases.py --setting ixi2oasis --cases 0440_0441 0445_0446
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'task3'))
import run_experiments as R   # noqa: E402  (paths and experiment definitions)
import tm_eval as E           # noqa: E402

RESULTS = os.path.join(ROOT, 'task3', 'results')
T2 = os.path.join(ROOT, 'task2', 'results')
# case selection and the metrics in the figure titles: in-dataset runs come from the Task 2 results of the classmate,
# the cross-dataset runs from task3/results (the images themselves are produced by re-running the inference)
METRICS = {'oasis': os.path.join(T2, 'task2_OASIS_TransMorph', 'per_case_metrics.csv'),
           'ixi': os.path.join(T2, 'task2_IXI_TransMorph', 'per_case_metrics.csv'),
           'oasis2ixi': os.path.join(RESULTS, 'oasis2ixi', 'per_case_metrics.csv'),
           'ixi2oasis': os.path.join(RESULTS, 'ixi2oasis', 'per_case_metrics.csv')}
OUT = os.path.join(ROOT, 'task4', 'figures')
SLICE_AXIS = 1                    # axis of length 192 -> axial slices, anterior up after rot90
WINDOW = (0.0, 0.5)               # common display window of all intensity panels (99th percentile of brain ~0.43)
DIFF_MAX = 0.3
DISP_MAX = 10.0                   # voxels

_rng = np.random.default_rng(0)
LABEL_CMAP = ListedColormap(np.vstack([[0, 0, 0, 1], np.c_[_rng.uniform(0.15, 1, (255, 3)), np.ones(255)]]))


def sl(v, idx):
    return np.rot90(np.take(v, idx, axis=SLICE_AXIS))


def grid_slice(flow, idx, step=8, width=1.0):
    """Deformed regular grid in the slice: lines at multiples of `step` voxels of the two in-plane coordinates,
    sampled at x + u(x) (i.e. in the same backward-mapping convention as the warped image)."""
    ax = [a for a in range(3) if a != SLICE_AXIS]
    base = np.meshgrid(*[np.arange(s) for s in flow.shape[1:]], indexing='ij')
    v = np.zeros(np.take(flow[0], idx, axis=SLICE_AXIS).shape, np.float32)
    for a in ax:
        c = np.take(base[a] + flow[a], idx, axis=SLICE_AXIS)
        d = np.abs((c + step / 2) % step - step / 2)          # distance to the nearest grid line
        v = np.maximum(v, np.clip(1 - d / width, 0, 1))
    return v


def infer(model, device, mov, fix, mseg):
    import torch
    xt = torch.from_numpy(mov[None, None]).to(device)
    yt = torch.from_numpy(fix[None, None]).to(device)
    with torch.no_grad():
        x_def, flow_t = model(torch.cat((xt, yt), 1))
        labels = sorted(set(np.unique(mseg).tolist()) | {0})
        rseg = E.warp_labels_onehot_bilinear(mseg, flow_t.float(), labels)
    return x_def[0, 0].float().cpu().numpy(), flow_t[0].float().cpu().numpy(), rseg


def render(setting, case, tag, row, model, device, files, names, out_dir):
    e = R.EXPERIMENTS[setting]
    mov, fix, mseg, fseg = E.load_case(e['dataset'], files[names.index(case)], R.IXI_ATLAS)
    reg, flow, rseg = infer(model, device, mov, fix, mseg)
    jac = E.jacobian_np_gradient(flow)
    mag = np.sqrt((flow ** 2).sum(0))
    idx = fix.shape[SLICE_AXIS] // 2
    folded_pct = 100.0 * np.mean(jac <= 0)

    mismatch = ((rseg != fseg) & ((rseg > 0) | (fseg > 0))).astype(np.float32)
    panels = [
        [(sl(mov, idx), 'Moving', 'gray', WINDOW), (sl(fix, idx), 'Fixed', 'gray', WINDOW),
         (sl(reg, idx), 'Registered', 'gray', WINDOW),
         (sl(np.abs(fix - mov), idx), '|Fixed - Moving|', 'magma', (0, DIFF_MAX)),
         (sl(np.abs(fix - reg), idx), '|Fixed - Registered|', 'magma', (0, DIFF_MAX)),
         (sl(mag, idx), 'Displacement (vox)', 'viridis', (0, DISP_MAX))],
        [(sl(mseg, idx), 'Moving labels', LABEL_CMAP, (0, 255)), (sl(fseg, idx), 'Fixed labels', LABEL_CMAP, (0, 255)),
         (sl(rseg, idx), 'Registered labels', LABEL_CMAP, (0, 255)),
         (sl(mismatch, idx), 'Label mismatch', 'gray_r', (0, 1)),
         (np.rot90(grid_slice(flow, idx)), 'Deformed grid', 'gray', (0, 1)),
         (sl(jac, idx), 'Jacobian det.', 'coolwarm', (0, 2))],
    ]
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.6))
    for r_i in range(2):
        for c_i in range(6):
            a = axes[r_i, c_i]
            im, t, cm, lim = panels[r_i][c_i]
            h = a.imshow(im, cmap=cm, vmin=lim[0], vmax=lim[1], interpolation='nearest')
            a.set_title(t, fontsize=11)
            a.axis('off')
            if t.startswith('Jacobian'):
                fold = np.ma.masked_where(im > 0, np.ones_like(im))
                a.imshow(fold, cmap=ListedColormap(['black']), interpolation='nearest')   # folded voxels, |J| <= 0
                plt.colorbar(h, ax=a, fraction=0.046)
            if t.startswith('Displacement'):
                plt.colorbar(h, ax=a, fraction=0.046)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{setting}_{tag}_{case}.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path, folded_pct, row['nonpos_jac_pct']


def pick(df):
    return {'best': df.loc[df.dice_official.idxmax(), 'case'], 'worst': df.loc[df.dice_official.idxmin(), 'case']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', choices=list(R.EXPERIMENTS))
    ap.add_argument('--cases', nargs='+')
    ap.add_argument('--auto', action='store_true')
    ap.add_argument('--rank', choices=list(R.EXPERIMENTS))
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    if args.rank:
        df = pd.read_csv(METRICS[args.rank])
        cols = [c for c in ['case', 'dice_official', 'dice_official_before', 'dice_common16', 'nonpos_jac_pct',
                            'mean_abs_disp_vox', 'hd95_official'] if c in df]
        print(df[cols].sort_values('dice_official').round(4).to_string(index=False))
        return

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jobs = {}
    if args.auto:
        for s in R.EXPERIMENTS:
            df = pd.read_csv(METRICS[s])
            jobs[s] = [(tag, c) for tag, c in pick(df).items()]
    else:
        assert args.setting and args.cases, 'give --setting and --cases (or --auto / --rank)'
        jobs[args.setting] = [('case', c) for c in args.cases]

    for s, todo in jobs.items():
        e = R.EXPERIMENTS[s]
        df = pd.read_csv(METRICS[s]).set_index('case')
        model, _ = E.build_model(R.REPO, e['model_code'], 'TransMorph', e['weights'], device)
        files, names = E.list_cases(e['dataset'], R.OASIS_DATA if e['dataset'] == 'oasis' else R.IXI_DATA)
        for tag, c in todo:
            path, pct_fig, pct_csv = render(s, c, tag, df.loc[c], model, device, files, names, args.out)
            print(f'{s:10s} {tag:9s} {c:12s} Dice {df.loc[c, "dice_official"]:.3f}  %|J|<=0 fig {pct_fig:.3f} / csv {pct_csv:.3f}'
                  f'  -> {os.path.relpath(path, ROOT)}', flush=True)
        del model
        torch.cuda.empty_cache()
        sys.modules.pop('models', None)      # the two model codes both live in a package called `models`
        for m in [k for k in sys.modules if k.startswith('models.')]:
            sys.modules.pop(m)


if __name__ == '__main__':
    main()
