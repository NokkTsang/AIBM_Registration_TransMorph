"""
Input compatibility check for the cross-dataset experiments (Task 3): array shape, dtype, intensity range and the
extent of the brain in the volume, for the OASIS validation pairs and the IXI test subjects / atlas.
Writes task3/results/input_stats.csv and prints a per-dataset summary.

Usage (repository root, inside the virtual environment):  python task3/check_inputs.py
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OASIS = os.path.join(ROOT, 'data', 'OASIS_L2R_2021_task03', 'Test')
IXI = os.path.join(ROOT, 'data', 'IXI_data')


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def stats(dataset, name, role, img, seg):
    img = np.asarray(img)
    fg = img > 0
    idx = np.nonzero(fg)
    ext = [int(i.max() - i.min() + 1) for i in idx]            # brain extent per axis (voxels)
    ctr = [float(i.mean()) for i in idx]                       # centre of mass of the foreground
    return dict(dataset=dataset, case=name, role=role, shape=tuple(img.shape), dtype=str(img.dtype),
                min=float(img.min()), max=float(img.max()), fg_mean=float(img[fg].mean()),
                fg_p99=float(np.percentile(img[fg], 99)), fg_fraction=float(fg.mean()),
                ext_ax0=ext[0], ext_ax1=ext[1], ext_ax2=ext[2],
                com_ax0=ctr[0], com_ax1=ctr[1], com_ax2=ctr[2],
                n_labels=int(len(np.unique(seg)) - (0 in np.unique(seg))))


rows = []
for f in sorted(glob.glob(os.path.join(OASIS, '*.pkl'))):
    x, y, xs, ys = load(f)
    n = os.path.splitext(os.path.basename(f))[0][2:]
    rows += [stats('OASIS', n, 'moving', x, xs), stats('OASIS', n, 'fixed', y, ys)]
x, xs = load(os.path.join(IXI, 'atlas.pkl'))
rows.append(stats('IXI', 'atlas', 'moving (atlas)', x, xs))
for f in sorted(glob.glob(os.path.join(IXI, 'Test', '*.pkl'))):
    y, ys = load(f)
    rows.append(stats('IXI', os.path.splitext(os.path.basename(f))[0], 'fixed (subject)', y, ys))

df = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, 'task3', 'results'), exist_ok=True)
df.to_csv(os.path.join(ROOT, 'task3', 'results', 'input_stats.csv'), index=False)

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
for (ds, role), g in df.groupby(['dataset', 'role']):
    print(f'\n{ds} / {role}: n={len(g)}  shapes={sorted(set(g["shape"]))}  dtypes={sorted(set(g["dtype"]))}')
    print(g[['min', 'max', 'fg_mean', 'fg_p99', 'fg_fraction', 'ext_ax0', 'ext_ax1', 'ext_ax2',
             'com_ax0', 'com_ax1', 'com_ax2', 'n_labels']].agg(['mean', 'std', 'min', 'max']).round(3).T.to_string())
