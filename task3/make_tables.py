"""
Result tables for Task 3 (cross-dataset generalisation).

In-dataset baselines (Task 2) are read from the classmate's results (task2/results/), the cross-dataset runs from
task3/results/. Written to task3/results/tables/ (UTF-8 with BOM, so that Excel shows the +/- sign correctly).

Usage (repository root, inside the virtual environment):  python task3/make_tables.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'task3'))
import tm_eval as E  # noqa: E402  (label groups)

T2 = os.path.join(ROOT, 'task2', 'results')
T3 = os.path.join(ROOT, 'task3', 'results')
OUT = os.path.join(T3, 'tables')
os.makedirs(OUT, exist_ok=True)

SRC = {   # setting -> (folder, model weights, evaluation data)
    'oasis': (os.path.join(T2, 'task2_OASIS_TransMorph'), 'OASIS weights', 'OASIS'),
    'ixi2oasis': (os.path.join(T3, 'ixi2oasis'), 'IXI weights', 'OASIS'),
    'ixi': (os.path.join(T2, 'task2_IXI_TransMorph'), 'IXI weights', 'IXI'),
    'oasis2ixi': (os.path.join(T3, 'oasis2ixi'), 'OASIS weights', 'IXI'),
}
cases = {k: pd.read_csv(os.path.join(v[0], 'per_case_metrics.csv')) for k, v in SRC.items()}
structs = {k: pd.read_csv(os.path.join(v[0], 'per_structure_dice.csv')) for k, v in SRC.items()}
groups = {k: pd.read_csv(os.path.join(SRC[k][0], 'ixi_group_dice.csv'), index_col=0) for k in ('ixi', 'oasis2ixi')}


def ms(s, d=3):
    return f'{s.mean():.{d}f} ± {s.std():.{d}f}'


def save(df, name, index=False):
    df.to_csv(os.path.join(OUT, name), index=index, encoding='utf-8-sig')
    print(f'\n=== {name}')
    print(df.to_string(index=index))


# ---- per-dataset tables (official metrics of the target dataset)
rows = []
for k in ('ixi', 'oasis2ixi'):
    d, g = cases[k], groups[k]
    rows.append({'Model': f'TransMorph ({SRC[k][1]})', 'Evaluation set': 'IXI test, atlas-to-patient',
                 'Setting': 'in-dataset (Task 2)' if k == 'ixi' else 'cross-dataset', 'n': len(d),
                 'Dice (mean ± std over subjects)': ms(d.dice_official),
                 'Dice (std pooled over structures x subjects)': f'{g.values.mean():.3f} ± {g.values.std():.3f}',
                 '% |J|<=0': ms(d.nonpos_jac_pct), 'SDlogJ (L2R formula)': ms(d.sdlogj_l2r_fullres, 4)})
rows.append({'Model': 'no registration (affine input)', 'Evaluation set': 'IXI test, atlas-to-patient',
             'Setting': 'initial', 'n': len(cases['ixi']),
             'Dice (mean ± std over subjects)': ms(cases['ixi'].dice_official_before)})
save(pd.DataFrame(rows), 'table_task3_oasis_to_ixi.csv')

rows = []
for k in ('oasis', 'ixi2oasis'):
    d = cases[k]
    rows.append({'Model': f'TransMorph ({SRC[k][1]})', 'Evaluation set': 'L2R 2021 Task 03 validation pairs',
                 'Setting': 'in-dataset (Task 2)' if k == 'oasis' else 'cross-dataset', 'n': len(d),
                 'Dice (35 labels)': ms(d.dice_official), 'HD95 (voxels)': ms(d.hd95_official),
                 'SDlogJ (official)': ms(d.sdlogj_official, 4), '% |J|<=0': ms(d.nonpos_jac_pct)})
rows.append({'Model': 'no registration', 'Evaluation set': 'L2R 2021 Task 03 validation pairs', 'Setting': 'initial',
             'n': len(cases['oasis']), 'Dice (35 labels)': ms(cases['oasis'].dice_official_before)})
save(pd.DataFrame(rows), 'table_task3_ixi_to_oasis.csv')

# ---- shared metrics, identical code for all four settings (16 regions present in both label protocols)
rows = []
for k in ('oasis', 'ixi2oasis', 'ixi', 'oasis2ixi'):
    d = cases[k]
    rows.append({'Evaluation data': SRC[k][2], 'Model weights': SRC[k][1].replace(' weights', ''),
                 'Setting': 'in-dataset' if k in ('oasis', 'ixi') else 'cross-dataset', 'n': len(d),
                 'Dice 16 common regions (before)': ms(d.dice_common16_before),
                 'Dice 16 common regions': ms(d.dice_common16), '% |J|<=0': ms(d.nonpos_jac_pct),
                 'SDlogJ (L2R formula, full-res)': ms(d.sdlogj_l2r_fullres, 4),
                 'mean |u| (voxels)': ms(d.mean_abs_disp_vox, 2)})
save(pd.DataFrame(rows), 'table_task3_shared.csv')

# ---- change relative to the in-dataset result (same subjects / pairs)
rows = []
for tgt, inn, crs in [('IXI', 'ixi', 'oasis2ixi'), ('OASIS', 'oasis', 'ixi2oasis')]:
    a, b = cases[inn], cases[crs]
    assert list(a.case) == list(b.case)
    for metric, col in [('Dice 16 common regions', 'dice_common16'), ('official Dice', 'dice_official')]:
        d = b[col] - a[col]
        rows.append({'Evaluation data': tgt, 'Metric': metric, 'in-dataset': round(a[col].mean(), 4),
                     'cross-dataset': round(b[col].mean(), 4), 'abs. change': round(d.mean(), 4),
                     'rel. change (%)': round(100 * (b[col].mean() / a[col].mean() - 1), 1),
                     'per-case change min / max': f'{d.min():+.3f} / {d.max():+.3f}',
                     'cases improved': f'{int((d > 0).sum())}/{len(d)}'})
    gain_in = a.dice_common16.mean() - a.dice_common16_before.mean()
    gain_cr = b.dice_common16.mean() - b.dice_common16_before.mean()
    rows.append({'Evaluation data': tgt, 'Metric': 'share of the initial-to-in-dataset Dice gain kept (16 regions)',
                 'in-dataset': 1.0, 'cross-dataset': round(gain_cr / gain_in, 3)})
    for metric, col, dg in [('% |J|<=0', 'nonpos_jac_pct', 3), ('mean |u| (voxels)', 'mean_abs_disp_vox', 2),
                            ('SDlogJ (L2R formula)', 'sdlogj_l2r_fullres', 4)]:
        rows.append({'Evaluation data': tgt, 'Metric': metric, 'in-dataset': round(a[col].mean(), dg),
                     'cross-dataset': round(b[col].mean(), dg), 'abs. change': round(b[col].mean() - a[col].mean(), dg)})
save(pd.DataFrame(rows), 'table_task3_change.csv')

# ---- structure-wise (16 regions, left/right merged; only labels present in both label protocols)
inv = {lab: g for g, labs in E.COMMON_GROUPS.items() for lab in labs}
reg = {}
for k in cases:
    s = structs[k][structs[k].fs_id.isin(E.COMMON_FS)].copy()
    s['region'] = s.fs_id.map(inv)
    reg[k] = s.groupby(['case', 'region'])[['dice_bilinear', 'dice_before']].mean().groupby('region').mean()
t = pd.DataFrame({
    'OASIS: OASIS weights': reg['oasis'].dice_bilinear, 'OASIS: IXI weights': reg['ixi2oasis'].dice_bilinear,
    'OASIS: change': reg['ixi2oasis'].dice_bilinear - reg['oasis'].dice_bilinear,
    'IXI: IXI weights': reg['ixi'].dice_bilinear, 'IXI: OASIS weights': reg['oasis2ixi'].dice_bilinear,
    'IXI: change': reg['oasis2ixi'].dice_bilinear - reg['ixi'].dice_bilinear,
    'OASIS: initial': reg['oasis'].dice_before, 'IXI: initial': reg['ixi'].dice_before,
}).sort_values('IXI: IXI weights', ascending=False)
save(t.round(3), 'table_task3_regions.csv', index=True)
print('\nlargest drops  OASIS data:', t['OASIS: change'].sort_values().head(3).round(3).to_dict())
print('largest drops  IXI data  :', t['IXI: change'].sort_values().head(3).round(3).to_dict())
print('smallest drops OASIS data:', t['OASIS: change'].sort_values().tail(3).round(3).to_dict())
print('smallest drops IXI data  :', t['IXI: change'].sort_values().tail(3).round(3).to_dict())
print('correlation of the regional changes between the two directions:',
      round(float(np.corrcoef(t['OASIS: change'], t['IXI: change'])[0, 1]), 2))
