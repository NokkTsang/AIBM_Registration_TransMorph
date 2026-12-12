"""
tm_eval.py - TransMorph inference + evaluation on OASIS (Learn2Reg 2021 Task 03) and IXI (atlas-to-patient).

Adapted from the Task 2 notebook (TransMorph_Task2_OASIS_IXI.ipynb). The metric and protocol code is unchanged;
the only change is that model construction was moved into `build_model()` so that it can be reused for rendering.

One script for both datasets (and for the Task 3 cross-dataset runs):
    --dataset     which data / protocol to evaluate on        (oasis | ixi)
    --model_code  which repo model code the weights belong to (oasis | ixi; default = dataset)

Outputs (in --out_dir):
    per_case_metrics.csv        one row per registration
    per_structure_dice.csv      one row per (case, label)
    ixi_group_dice.csv          (IXI protocol) 17 grouped structures x cases, as in IXI/analysis.py
    summary.json                aggregated metrics + run info
    disp_halfres_float16/       deformation fields, x0.5 resolution, float16 (Learn2Reg submission format)
    disp_fullres_float16/       full-resolution fields (only with --save_full_flow)
    registered/                 registered image (float16) + registered label map (FreeSurfer IDs)

Metric definitions
  OASIS official (= repo OASIS/evaluation.py / Learn2Reg):
      flow -> zoom x0.5 (order 2) -> float16 -> zoom x2 (order 2); labels warped with nearest neighbour
      (scipy map_coordinates); Dice averaged over the 35 labels present in both fixed and moving;
      HD95 with unit spacing; SDlogJ = std(log(clip(J + 3)))  [sic, official formula].
  IXI official (= repo IXI/infer_TransMorph.py + IXI/analysis.py):
      labels one-hot encoded, warped with bilinear interpolation, argmax; Dice per label;
      30 labels grouped into 17 structures (L/R averaged); mean +- std over all (structure, subject)
      entries; % of voxels with |J| <= 0 using np.gradient on the full-resolution flow.
  Shared (identical code for both datasets, for the cross-dataset table):
      bilinear one-hot warp; Dice over the 29 labels present in BOTH label protocols
      (IXI's 30 evaluation labels minus CSF, which OASIS does not have), averaged L/R into 16 regions;
      % |J| <= 0 (np.gradient, full-res flow); SDlogJ with the Learn2Reg formula on the full-res flow.
"""
import argparse, gc, glob, json, os, pickle, sys, time

import numpy as np

# ------------------------------------------------------------------ label definitions (FreeSurfer IDs)
FS_NAMES = {0: 'Unknown', 2: 'Left-Cerebral-White-Matter', 3: 'Left-Cerebral-Cortex', 4: 'Left-Lateral-Ventricle',
            5: 'Left-Inf-Lat-Vent', 7: 'Left-Cerebellum-White-Matter', 8: 'Left-Cerebellum-Cortex',
            10: 'Left-Thalamus', 11: 'Left-Caudate', 12: 'Left-Putamen', 13: 'Left-Pallidum', 14: '3rd-Ventricle',
            15: '4th-Ventricle', 16: 'Brain-Stem', 17: 'Left-Hippocampus', 18: 'Left-Amygdala', 24: 'CSF',
            26: 'Left-Accumbens', 28: 'Left-VentralDC', 30: 'Left-vessel', 31: 'Left-choroid-plexus',
            41: 'Right-Cerebral-White-Matter', 42: 'Right-Cerebral-Cortex', 43: 'Right-Lateral-Ventricle',
            44: 'Right-Inf-Lat-Vent', 46: 'Right-Cerebellum-White-Matter', 47: 'Right-Cerebellum-Cortex',
            49: 'Right-Thalamus', 50: 'Right-Caudate', 51: 'Right-Putamen', 52: 'Right-Pallidum',
            53: 'Right-Hippocampus', 54: 'Right-Amygdala', 58: 'Right-Accumbens', 60: 'Right-VentralDC',
            62: 'Right-vessel', 63: 'Right-choroid-plexus', 72: '5th-Ventricle', 77: 'WM-hypointensities',
            80: 'non-WM-hypointensities', 85: 'Optic-Chiasm', 251: 'CC_Posterior', 252: 'CC_Mid_Posterior',
            253: 'CC_Central', 254: 'CC_Mid_Anterior', 255: 'CC_Anterior'}

# OASIS (neurite-oasis seg35) index -> FreeSurfer ID
OASIS_TO_FS = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5, 5: 7, 6: 8, 7: 10, 8: 11, 9: 12, 10: 13, 11: 14, 12: 15, 13: 16,
               14: 17, 15: 18, 16: 26, 17: 28, 18: 30, 19: 31, 20: 41, 21: 42, 22: 43, 23: 44, 24: 46, 25: 47,
               26: 49, 27: 50, 28: 51, 29: 52, 30: 53, 31: 54, 32: 58, 33: 60, 34: 62, 35: 63}
OASIS_EVAL_FS = [OASIS_TO_FS[i] for i in range(1, 36)]

# IXI: the 46 classes used by the repo (IXI/TransMorph/data/trans.py, Seg_norm) and the 30 evaluation labels
IXI_SEG_TABLE = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 30, 31, 41, 42, 43, 44, 46,
                 47, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, 72, 77, 80, 85, 251, 252, 253, 254, 255]
IXI_EVAL_FS = [2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 28, 31,
               41, 42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60, 63]
# 17 grouped structures of IXI/analysis.py (`outstruct`)
IXI_GROUPS = {'Brain-Stem': [16], 'Thalamus': [10, 49], 'Cerebellum-Cortex': [8, 47],
              'Cerebral-White-Matter': [2, 41], 'Cerebellum-White-Matter': [7, 46], 'Putamen': [12, 51],
              'VentralDC': [28, 60], 'Pallidum': [13, 52], 'Caudate': [11, 50], 'Lateral-Ventricle': [4, 43],
              'Hippocampus': [17, 53], '3rd-Ventricle': [14], '4th-Ventricle': [15], 'Amygdala': [18, 54],
              'Cerebral-Cortex': [3, 42], 'CSF': [24], 'choroid-plexus': [31, 63]}
# Shared label set: in both protocols (IXI eval labels minus CSF) -> 16 regions
COMMON_GROUPS = {k: v for k, v in IXI_GROUPS.items() if k != 'CSF'}
COMMON_FS = sorted(sum(COMMON_GROUPS.values(), []))


# ------------------------------------------------------------------ data loading
def pkload(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)


def list_cases(dataset, data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, '*.pkl')))
    files = [f for f in files if os.path.basename(f).lower() not in ('atlas.pkl', 'altas.pkl')]
    names = []
    for f in files:
        n = os.path.splitext(os.path.basename(f))[0]
        names.append(n[2:] if (dataset == 'oasis' and n.startswith('p_')) else n)
    return files, names


def load_case(dataset, file, atlas=None):
    """Returns moving, fixed, moving_seg, fixed_seg; labels as FreeSurfer IDs (int16)."""
    if dataset == 'oasis':
        x, y, xs, ys = pkload(file)                        # x = moving, y = fixed
        lut = np.zeros(256, np.int16)
        for k, v in OASIS_TO_FS.items():
            lut[k] = v
        xs, ys = lut[np.asarray(xs).astype(np.int64)], lut[np.asarray(ys).astype(np.int64)]
    else:
        x, xs = pkload(atlas)                              # atlas = moving
        y, ys = pkload(file)                               # subject = fixed
        known = np.array(IXI_SEG_TABLE)
        # Seg_norm maps any label not in the table to 0; replicate that
        xs = np.where(np.isin(xs, known), xs, 0).astype(np.int16)
        ys = np.where(np.isin(ys, known), ys, 0).astype(np.int16)
    return (np.asarray(x, np.float32), np.asarray(y, np.float32), xs.astype(np.int16), ys.astype(np.int16))


# ------------------------------------------------------------------ warping / metrics
def warp_torch(src, flow, mode):
    """VoxelMorph SpatialTransformer (identical to the repo's). src (1,C,D,H,W), flow (1,3,D,H,W)."""
    import torch
    import torch.nn.functional as F
    shape = flow.shape[2:]
    grid = torch.stack(torch.meshgrid([torch.arange(s, device=flow.device) for s in shape], indexing='ij'))
    new = grid[None].float() + flow
    for i in range(3):
        new[:, i] = 2 * (new[:, i] / (shape[i] - 1) - 0.5)
    new = new.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
    return F.grid_sample(src, new, align_corners=True, mode=mode)


def warp_labels_onehot_bilinear(seg, flow_t, labels):
    """IXI-style label warping: one-hot -> bilinear warp per channel -> argmax (memory-light running argmax)."""
    import torch
    best_val = None
    for k, lab in enumerate(labels):
        ch = torch.from_numpy((seg == lab).astype(np.float32))[None, None].to(flow_t.device)
        w = warp_torch(ch, flow_t, 'bilinear')[0, 0]
        if best_val is None:
            best_val, best_idx = w, torch.zeros_like(w, dtype=torch.long)
        else:
            upd = w > best_val                              # strict '>' = first max wins, like torch.argmax
            best_val = torch.where(upd, w, best_val)
            best_idx = torch.where(upd, torch.full_like(best_idx, k), best_idx)
    return np.asarray(labels, np.int16)[best_idx.cpu().numpy()]


def dice(a, b, lab):
    A, B = a == lab, b == lab
    return 2.0 * np.logical_and(A, B).sum() / (A.sum() + B.sum() + 1e-5)


def jacobian_np_gradient(disp):
    """= utils.jacobian_determinant_vxm in the repo (np.gradient on disp + identity grid). disp: (3,D,H,W)."""
    d = disp.transpose(1, 2, 3, 0)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in d.shape[:-1]], indexing='ij'), -1)
    J = np.gradient(d + grid)
    dx, dy, dz = J[0], J[1], J[2]
    return (dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
            - dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
            + dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0]))


def jacobian_l2r(disp):
    """Copied from the official Learn2Reg / repo OASIS/evaluation.py. disp: (1,3,D,H,W)."""
    import scipy.ndimage
    k = [np.array([-0.5, 0, 0.5]).reshape(s) for s in [(1, 3, 1, 1), (1, 1, 3, 1), (1, 1, 1, 3)]]
    g = lambda kk: np.stack([scipy.ndimage.correlate(disp[:, c], kk, mode='constant', cval=0.0)
                             for c in range(3)], axis=1)
    J = np.concatenate([g(kk) for kk in k], 0) + np.eye(3).reshape(3, 3, 1, 1, 1)
    J = J[:, :, 2:-2, 2:-2, 2:-2]
    return (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
            - J[1, 0] * (J[0, 1] * J[2, 2] - J[0, 2] * J[2, 1])
            + J[2, 0] * (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]))


def sdlogj_l2r(disp):
    return float(np.log((jacobian_l2r(disp[None]) + 3).clip(1e-9, 1e9)).std())


def group_dice(per_label, groups):
    return {g: float(np.mean([per_label[l] for l in labs])) for g, labs in groups.items()}


# ------------------------------------------------------------------ model
def build_model(repo, model_code, config_name, weights, device):
    """Instantiate the repo's TransMorph of the dataset the weights were trained on and load the weights.

    The OASIS and IXI model codes differ (OASIS predicts the flow at half resolution and upsamples it,
    IXI has an additional full-resolution decoder level), so the weights only load into their own model code.
    """
    import torch
    sys.path.insert(0, os.path.join(repo, {'oasis': 'OASIS', 'ixi': 'IXI'}[model_code], 'TransMorph'))
    import models.TransMorph as TM
    config = TM.CONFIGS[config_name]
    model = TM.TransMorph(config)
    ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt)
    return model.to(device).eval(), config


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['oasis', 'ixi'])
    ap.add_argument('--model_code', choices=['oasis', 'ixi'], default=None,
                    help='repo model code the weights were trained with (default: same as --dataset)')
    ap.add_argument('--repo', required=True)
    ap.add_argument('--data_dir', required=True, help='OASIS: folder of pair .pkl; IXI: folder of subject .pkl')
    ap.add_argument('--atlas', default=None, help='IXI atlas.pkl (moving image)')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--config', default='TransMorph', help="repo config name, e.g. 'TransMorph', 'TransMorph-Large'")
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--save_full_flow', action='store_true')
    ap.add_argument('--no_hd95', action='store_true')
    ap.add_argument('--max_cases', type=int, default=0)
    args = ap.parse_args()
    model_code = args.model_code or args.dataset
    if args.dataset == 'ixi':
        assert args.atlas and os.path.exists(args.atlas), '--atlas is required for IXI'

    import torch
    import pandas as pd
    from scipy.ndimage import map_coordinates, zoom

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, config = build_model(args.repo, model_code, args.config, args.weights, device)
    sys.path.insert(1, os.path.join(args.repo, 'OASIS'))           # surface_distance package (HD95)
    from surface_distance import compute_surface_distances, compute_robust_hausdorff
    print(f'device={device} | data={args.dataset} | model code={model_code} | config={args.config} | '
          f'weights={os.path.basename(args.weights)}')

    files, names = list_cases(args.dataset, args.data_dir)
    if args.max_cases:
        files, names = files[:args.max_cases], names[:args.max_cases]
    assert files, f'no .pkl files in {args.data_dir}'
    d_half = os.path.join(args.out_dir, 'disp_halfres_float16')
    d_full = os.path.join(args.out_dir, 'disp_fullres_float16')
    d_reg = os.path.join(args.out_dir, 'registered')
    for d in [d_half, d_reg] + ([d_full] if args.save_full_flow else []):
        os.makedirs(d, exist_ok=True)

    case_rows, label_rows, group_rows = [], [], []
    for n, (fp, name) in enumerate(zip(files, names)):
        t0 = time.time()
        x, y, xs, ys = load_case(args.dataset, fp, args.atlas)
        assert x.shape == tuple(config.img_size), f'{name}: image shape {x.shape} != model input {config.img_size}'
        xt = torch.from_numpy(x[None, None]).to(device)
        yt = torch.from_numpy(y[None, None]).to(device)
        with torch.no_grad():
            x_def, flow_t = model(torch.cat((xt, yt), 1))
            labels_m = sorted(set(np.unique(xs).tolist()) | {0})
            seg_bil = warp_labels_onehot_bilinear(xs, flow_t.float(), labels_m)
        flow = flow_t[0].float().cpu().numpy()
        x_def = x_def[0, 0].float().cpu().numpy()

        # ---- shared metrics (identical for both datasets)
        d_bil = {l: dice(ys, seg_bil, l) for l in sorted(set(OASIS_EVAL_FS) | set(IXI_EVAL_FS))}
        d_aff = {l: dice(ys, xs, l) for l in d_bil}
        jac = jacobian_np_gradient(flow)
        row = dict(case=name,
                   dice_common16=np.mean(list(group_dice(d_bil, COMMON_GROUPS).values())),
                   dice_common16_before=np.mean(list(group_dice(d_aff, COMMON_GROUPS).values())),
                   nonpos_jac_pct=100.0 * np.mean(jac <= 0),
                   sdlogj_l2r_fullres=sdlogj_l2r(flow),
                   mean_abs_disp_vox=float(np.sqrt((flow ** 2).sum(0)).mean()))

        # ---- dataset-specific official protocol
        if args.dataset == 'oasis':
            half = np.array([zoom(flow[i], 0.5, order=2) for i in range(3)]).astype(np.float16)
            up = np.array([zoom(half[i].astype(np.float32), 2, order=2) for i in range(3)])
            idt = np.meshgrid(*[np.arange(s) for s in ys.shape], indexing='ij')
            seg_nn = map_coordinates(xs, idt + up, order=0)
            present = [l for l in OASIS_EVAL_FS if (ys == l).any() and (xs == l).any()]
            d_off = {l: dice(ys, seg_nn, l) for l in OASIS_EVAL_FS}
            row['dice_official'] = np.mean([d_off[l] for l in present])
            row['dice_official_before'] = np.mean([d_aff[l] for l in present])
            row['sdlogj_official'] = sdlogj_l2r(up)
            if not args.no_hd95:
                hd = []
                for l in present:
                    if not (seg_nn == l).any():
                        hd.append(np.inf); continue
                    hd.append(compute_robust_hausdorff(compute_surface_distances(ys == l, seg_nn == l, np.ones(3)), 95.))
                row['hd95_official'] = float(np.mean(hd))
            eval_labels = OASIS_EVAL_FS
        else:
            half = np.array([zoom(flow[i], 0.5, order=2) for i in range(3)]).astype(np.float16)
            d_off = d_bil
            gd = group_dice(d_off, IXI_GROUPS)
            row['dice_official'] = np.mean(list(gd.values()))
            row['dice_official_before'] = np.mean(list(group_dice(d_aff, IXI_GROUPS).values()))
            group_rows.append(dict(case=name, **gd))
            eval_labels = IXI_EVAL_FS
        row['seconds'] = time.time() - t0
        case_rows.append(row)
        for l in eval_labels:
            label_rows.append(dict(case=name, fs_id=l, structure=FS_NAMES[l], in_fixed=bool((ys == l).any()),
                                   in_moving=bool((xs == l).any()), dice_official=d_off[l], dice_bilinear=d_bil[l],
                                   dice_before=d_aff[l]))

        # ---- save outputs
        np.savez(os.path.join(d_half, f'disp_{name}.npz'), half)
        if args.save_full_flow:
            np.savez_compressed(os.path.join(d_full, f'disp_{name}.npz'), flow.astype(np.float16))
        np.savez_compressed(os.path.join(d_reg, f'{name}.npz'), registered=x_def.astype(np.float16),
                            registered_seg=seg_bil.astype(np.int16))
        extra = f" HD95={row['hd95_official']:.3f}" if 'hd95_official' in row else ''
        print(f"[{n + 1}/{len(files)}] {name}: Dice={row['dice_official']:.4f} (before {row['dice_official_before']:.4f})"
              f"{extra} common16={row['dice_common16']:.4f} %|J|<=0={row['nonpos_jac_pct']:.3f} "
              f"({row['seconds']:.0f}s)", flush=True)
        del xt, yt, x_def, flow_t, flow, half, jac, seg_bil, x, y, xs, ys
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()

    cases = pd.DataFrame(case_rows)
    cases.to_csv(os.path.join(args.out_dir, 'per_case_metrics.csv'), index=False)
    pd.DataFrame(label_rows).to_csv(os.path.join(args.out_dir, 'per_structure_dice.csv'), index=False)
    summ = {c: dict(mean=float(cases[c].mean()), std=float(cases[c].std()))
            for c in cases.columns if c not in ('case', 'seconds')}
    if group_rows:
        g = pd.DataFrame(group_rows).set_index('case')
        g.to_csv(os.path.join(args.out_dir, 'ixi_group_dice.csv'))
        # IXI/analysis.py convention: mean and std over all (structure, subject) entries
        summ['dice_official_paper_convention'] = dict(mean=float(g.values.mean()), std=float(g.values.std()))
    summ['run_info'] = dict(dataset=args.dataset, model_code=model_code, config=args.config,
                            weights=os.path.basename(args.weights), n_cases=len(cases), device=device,
                            torch=torch.__version__,
                            gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=2)
    print('\n' + json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()