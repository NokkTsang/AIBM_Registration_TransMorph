"""
Per-case statistics used to interpret the qualitative results of Task 4 (written to task4/case_stats.csv).

For every case of the four settings (oasis, ixi, oasis2ixi, ixi2oasis) the inference is repeated (a few seconds per
case) to obtain the displacement field, and the following quantities are stored:

    disp_brain / disp_background   mean displacement magnitude (voxels) inside / outside the head
                                   (head = voxels with intensity > 0.02 in the fixed or the moving image)
    fixed_sharpness                mean Gaussian gradient magnitude (sigma = 1) inside the head of the fixed image
    fixed_end_area                 cross-section of the fixed image in the three outermost slices along the
                                   anterior-posterior axis (size 224), relative to its largest cross-section; values
                                   far above ~0.02 mean that the volume is cut off at one end

Usage (repository root, inside the virtual environment):  python task4/case_stats.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_gradient_magnitude

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'task3'))
import run_experiments as R   # noqa: E402
import tm_eval as E           # noqa: E402

THR = 0.02


def image_stats(fix):
    fg = fix > THR
    z = np.nonzero(fg)[2]
    area = fg.sum((0, 1))
    end = max(area[z.min():z.min() + 3].mean(), area[z.max() - 2:z.max() + 1].mean()) / area.max()
    return float(gaussian_gradient_magnitude(fix, 1.0)[fg].mean()), float(end)


def main():
    device = 'cuda'
    rows = []
    for setting, e in R.EXPERIMENTS.items():
        model, _ = E.build_model(R.REPO, e['model_code'], 'TransMorph', e['weights'], device)
        files, names = E.list_cases(e['dataset'], R.OASIS_DATA if e['dataset'] == 'oasis' else R.IXI_DATA)
        for n, (f, name) in enumerate(zip(files, names)):
            mov, fix, _, _ = E.load_case(e['dataset'], f, R.IXI_ATLAS)
            with torch.no_grad():
                _, flow = model(torch.cat((torch.from_numpy(mov[None, None]).to(device),
                                           torch.from_numpy(fix[None, None]).to(device)), 1))
            mag = np.sqrt((flow[0].float().cpu().numpy() ** 2).sum(0))
            head = (fix > THR) | (mov > THR)
            sharp, end = image_stats(fix)
            rows.append(dict(setting=setting, case=name, disp_brain=mag[head].mean(),
                             disp_background=mag[~head].mean(), fixed_sharpness=sharp, fixed_end_area=end))
            if (n + 1) % 20 == 0:
                print(f'{setting}: {n + 1}/{len(files)}', flush=True)
        del model
        torch.cuda.empty_cache()
        for m in [k for k in sys.modules if k == 'models' or k.startswith('models.')]:
            sys.modules.pop(m)
    out = os.path.join(ROOT, 'task4', 'case_stats.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('written', out)


if __name__ == '__main__':
    main()
