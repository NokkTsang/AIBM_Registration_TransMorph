# AIBM Project 2 — Image Registration (TransMorph)

Foundations of AI in Biomedicine

---

## 1. Project in one paragraph

Reproduce selected results of **TransMorph** (Chen et al., *Medical Image Analysis* 82, 102615, 2022), a Transformer–ConvNet model for unsupervised 3D deformable image registration. We use the **public pretrained weights and official inference scripts only** (no training in the main tasks) on two brain-MRI datasets, **OASIS** and **IXI**, and then test **cross-dataset generalization** (OASIS-model → IXI, IXI-model → OASIS) without any retraining or fine-tuning. The emphasis is on *reproducibility and generalizability*, not on beating the paper's numbers.

## 2. Tasks and points

| # | Task |
|---|------|
| 1 | Understand the method (theory section of the report) |
| 2 | Reproduce results within each dataset (OASIS 20 + IXI 20) |
| 3 | Cross-dataset generalization (10 + 10 + 10 for comparison) |
| 4 | Qualitative evaluation and reproducibility |
| B | Bonus: compare one more TransMorph variant (diff / bspl / Bayes) |

### Task 1 — Understand the method (15)
Be able to explain: what registration aims to do; fixed vs. moving image; how a deformation field warps an image; TransMorph's main architecture; how the Transformer differs conceptually from a CNN registration model; why training needs no manual segmentation labels; what the deformation regularizer contributes; the intended differences between the four variants.

### Task 2 — Reproduce within each dataset (40)
For **each** of OASIS and IXI:
- Run inference with the pretrained TransMorph and the dataset's **official registration protocol**.
- **Save** predicted deformation fields and examples of registered images.
- Compute the official metrics:
  - OASIS: Dice, SDlogJ, HD95 (where available).
  - IXI: Dice, % of voxels with non-positive Jacobian determinant (|J| ≤ 0).
- Report structure-wise Dice where labels exist.
- Table per dataset (model, evaluation set, metrics, mean ± std), **plus** one table of *shared* metrics (Dice, % |J| ≤ 0) across datasets. State label-set / metric / protocol differences; do **not** treat numbers from different label sets or protocols as directly comparable.
- If something cannot be reproduced, explain why.

### Task 3 — Cross-dataset generalization (30)
1. OASIS-pretrained model → IXI images.
2. IXI-pretrained model → OASIS images.

Rules: released weights, inference only; no parameter updates; only the preprocessing needed for compatibility (document every deviation from the official pipeline); save deformation fields and registered images; evaluate with target-dataset labels where compatible; report Dice and % |J| ≤ 0; use only anatomically compatible labels for structure-wise comparison. If a model can't be applied directly (image size, intensity normalization, protocol), describe the issue and the workaround — never alter the weights.

Then compare with the in-dataset results (Task 2): size of the performance change, symmetry between the two directions, which structures are most robust, role of acquisition/population/preprocessing/resolution/label definitions, and the fact that results mix **dataset shift and protocol shift** (OASIS = inter-patient, IXI = atlas-to-patient).

### Task 4 — Qualitative evaluation and reproducibility (15)
- Inspect representative cases from **both datasets and both cross-dataset evaluations**: one good, one relatively poor; show fixed, moving, registered image and a visualization of the deformation; show typical errors / implausible deformations if observed.
- Discuss whether the visuals support the quantitative numbers (anatomical plausibility, whether visible errors show up in Dice / Jacobian).
- Compare in-dataset results to the paper / official implementation: reproduced or not, how close, possible sources of difference (preprocessing, data splits, interpolation, software versions, metric implementation), and whether the documentation was sufficient. Non-exact reproduction is not a failure — analysing why is the result.

### Bonus — Compare a TransMorph variant (15)
Evaluate ≥ 1 of TransMorph-diff / -bspl / -Bayes against standard TransMorph under the same protocol: Dice and Jacobian differences, diffeomorphism/plausibility, (Bayes) what the uncertainty shows and whether it flags hard cases, why it may be better/worse on the chosen (cross-)dataset. If you train/fine-tune, state data and procedure.

## 3. Method summary (TransMorph)

- Input: moving + fixed volume concatenated (2 channels). Output: dense 3D displacement field φ; a spatial transformer warps the moving image into the fixed space.
- Encoder: Swin Transformer (windowed self-attention → large effective receptive field, long-range spatial correspondence). Decoder: ConvNet with skip connections.
- Unsupervised loss = image similarity (NCC) + deformation regularizer (diffusion / smoothness). No ground-truth deformation needed; segmentations are used only for evaluation (Dice) in the standard setting.
- Variants:

| Variant | Idea |
|---|---|
| TransMorph | Hybrid Transformer–ConvNet, direct displacement field |
| TransMorph-diff | Probabilistic, velocity field + integration → diffeomorphic |
| TransMorph-bspl | B-spline parameterization → diffeomorphic |
| TransMorph-Bayes | Bayesian (dropout) → registration uncertainty |

## 4. Datasets and protocols

| | **IXI** | **OASIS** (Learn2Reg 2021 Task 03) |
|---|---|---|
| Protocol | **Atlas-to-patient** (fixed = atlas, moving = subject) | **Inter-patient** (subject pairs) |
| Data | 576 T1 MRI, 160×192×224, intensity [0,1]; split 403 / 58 / 115 (train/val/test) + 1 atlas (`atlas.pkl`) | Preprocessed `.pkl` provided by the TransMorph authors |
| Labels | 30 anatomical structures (FreeSurfer subcortical) — [list](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/Anatomical_Structures.md) | OASIS/FreeSurfer labels (check which labels are in the `.pkl` and map to IXI before cross-dataset comparison) |
| Official metrics | Dice, % \|J\| ≤ 0 | Dice, SDlogJ, HD95 |
| Pretrained weights | TransMorph (0.8 GB) + Bayes / diff / bspl | TransMorph (0.8 GB), TransMorph-Large (1.69 GB) |
| Data download | Google Drive (1.44 GB) — link in IXI page | Google Drive (1.3 GB) — link in OASIS page |

### Published reference numbers

Two sources exist and they **do not fully agree**: the paper (MedIA 2022, Tables 3 and 5) and the official repo pages (updated later, e.g. on 09/07/2022 the label warping was changed from nearest-neighbour to bilinear/trilinear). Report both and discuss the gap in Task 4.

**IXI, atlas-to-patient, 30 labels, test set (115 subjects)** — Dice, % of voxels with |J| ≤ 0

| Model | Paper Table 3 Dice | Repo page Dice | % \|J\|≤0 (paper = repo) |
|---|---|---|---|
| TransMorph | 0.754 ± 0.124 | 0.753 ± 0.123 | 1.579 ± 0.328 |
| TransMorph-Bayes | 0.753 ± 0.123 | 0.754 ± 0.124 | 1.560 ± 0.333 |
| TransMorph-bspl | 0.761 ± 0.122 | 0.761 ± 0.122 | < 0.0001 |
| TransMorph-diff | 0.594 ± 0.163 | 0.594 ± 0.163 | < 0.0001 |

(For reference: affine 0.386, VoxelMorph-1/2 0.729/0.732, nnFormer 0.747; full baseline table in the IXI page / paper.)

**OASIS (Learn2Reg Task 03), 35 labels** — Dice, HD95, SDlogJ

| Set | Model | Paper Table 5 (DSC / HD95 / SDlogJ) | Repo page (DSC / SDlogJ / HD95) |
|---|---|---|---|
| Validation | TransMorph | 0.858 ± 0.014 / 1.494 ± 0.288 / 0.118 ± 0.019 | 0.8575 ± 0.0145 / 0.1253 / 1.4594 |
| Validation | TransMorph-Large | 0.862 ± 0.014 / 1.431 ± 0.282 / 0.128 ± 0.021 | 0.8623 ± 0.0144 / 0.1276 / 1.4315 |
| Test | TransMorph | 0.816 / 1.692 / 0.124 | 0.8162 ± 0.1541 / 0.1242 ± 0.0136 / 1.6920 ± 1.7587 |
| Test | TransMorph-Large | 0.820 / 1.656 / 0.124 | 0.8196 ± 0.1497 / 0.1244 ± 0.0148 / 1.6564 ± 1.7368 |

Caveats for comparing with these numbers:
- **Table 3's "inter-patient" column is the JHU dataset, which is not public** — it cannot be reproduced and is *not* OASIS. Do not use it as the OASIS reference.
- OASIS validation numbers come from the Learn2Reg leaderboard and test numbers from the organizers (server-side evaluation). We can only reproduce them locally on whichever OASIS split has labels; the official `submit_TransMorph.py` only writes displacement fields, so Dice / SDlogJ / HD95 must be computed with `OASIS/evaluation.py` or our own code (see §7). State which split we use.
- Per-structure Dice is **not** in the text tables: IXI per-structure Dice is in paper Figs. D.24 / D.25 and the authors' per-case CSVs in `IXI/Results/` (the 30 structures are listed in `IXI/Anatomical_Structures.md`); no per-structure OASIS table is provided, so we must compute it ourselves.
- The paper's Table 6 (ablations, validation/test Dice 0.756 / 0.745 / 0.753 / 0.754 …) and the XCAT-to-CT results are out of scope (XCAT data is not part of this project).

**Which split do we evaluate on?**
- **IXI: Test only** (115 subjects, atlas = fixed). Paper and repo both report the test set, so the 58 validation subjects are not needed and no validation numbers are listed above. ⚠ `infer_TransMorph.py` ships with `test_dir = '.../Val/'` by default (the CSV gets a `_Val` suffix) — it **must be changed to `Test/`**, otherwise the numbers are not comparable to the paper. This looks like a leftover default rather than a protocol error: the script explicitly supports both folders, the IXI page tells users to set `Test/`, and the authors' `IXI/Results/TransMorph_ncc_1_diffusion_1.csv` has 115 case rows (= the test set, not the 58 validation subjects).
- **OASIS: whichever split has labels in the provided `.pkl` files.** The official Learn2Reg validation/test scores are computed server-side, so they are only directly comparable if we submit our displacement fields to the challenge (Step 4 of the OASIS page; may need an account — to check). The authors' own `OASIS/Test/` folder (used as validation during training, contains segmentations) may be a different set from the leaderboard sets. Check the data first; until then keep both rows above as *reference only*, and in the report compare against the row that matches the split we actually used (or state that no exact match exists).

### Task 4 angle: paper vs. repo differences (source-of-discrepancy checklist)

The paper is frozen; the repo keeps changing. Concrete, checkable differences:
1. **Label interpolation.** The IXI page says that since 09/07/2022 the inference scripts warp labels with bilinear/trilinear instead of nearest neighbour ("better Dice for nearly all methods"). Current `infer_TransMorph.py` warps each one-hot label channel with `'bilinear'` and takes the `argmax`. The paper's and repo's IXI TransMorph Dice differ by only 0.001 (0.754 vs 0.753), so interpolation alone is unlikely to explain that gap — but we can **measure its effect ourselves** by running the same inference with `'nearest'` vs `'bilinear'` (one argument of `utils.register_model`) and reporting the Dice difference. This is a cheap, real ablation. Whether the paper's numbers were produced before or after the change is not stated (not verified).
2. **Repo page ≠ paper numbers** (§4 tables): TransMorph/Bayes swapped on IXI, different HD95/SDlogJ on OASIS validation. Possible causes: re-run/re-evaluated models, changed evaluation code, rounding, different checkpoint (`model_idx = -1` takes the last file in the folder, not necessarily "best" — check what is in the released folder).
3. **Metric implementation.** IXI uses `utils.jacobian_determinant_vxm` and reports a *fraction* in the CSV (multiply by 100 for %); OASIS uses the central-difference `jacobian_determinant` in `OASIS/evaluation.py` (crops 2 voxels at each border). Different implementations → % |J| ≤ 0 / SDlogJ not strictly comparable across datasets.
4. **Label handling.** IXI code uses 46 one-hot channels (`Seg_norm` remaps labels) while the paper evaluates 30 structures; OASIS uses 36 classes (35 + background). Verify how background and unused labels enter the mean Dice.
5. **OASIS output format.** Challenge flows are downsampled ×0.5 and stored as float16 (`submit_TransMorph.py`), whereas Task 2/3/4 need full-resolution flows.
6. **Training-loss description** (paper: MSE + diffusion for the brain inter-patient task; released OASIS code: NCC + Dice + diffusion) — see §7.3.
7. **Software/hardware**: record our PyTorch/CUDA/GPU versions; the authors used PyTorch on TITAN RTX / RTX 3090.
8. **Documentation quality** (needed for the Task 4 discussion): hard-coded `D:/DATA/...` paths, `Path_to_IXI_data` placeholders, hard-coded GPU index, default `Val/` folder, no script that evaluates OASIS locally, no environment/version file (`requirements.txt` has no versions).

## 5. References and links

- Paper: <https://www.sciencedirect.com/science/article/pii/S1361841522002432> (arXiv: <https://arxiv.org/abs/2111.10480>)
- **Official repo:** <https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration>
  - TransMorph on IXI (data, weights, instructions): <https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md>
  - TransMorph on OASIS (data, weights, instructions): <https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/OASIS/TransMorph_on_OASIS.md>
  - Errata: <https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/errata.md>
- OASIS dataset info: <https://github.com/adalca/medical-datasets/blob/master/neurite-oasis.md>
- IXI dataset: <https://brain-development.org/ixi-dataset/>
- Learn2Reg 2021 Task 03 leaderboard: <https://learn2reg.grand-challenge.org/evaluation/task-3-validation/leaderboard/>

## 6. Official repo structure (what matters for us)

```
TransMorph_Transformer_for_Medical_Image_Registration/
├── requirements.txt              # pystrum, torch, torchvision, natsort, numpy, scikit-image, timm
├── TransMorph/                   # generic (JHU-style) train/infer + models of all 4 variants
├── IXI/
│   ├── TransMorph_on_IXI.md      # instructions, weights links, benchmark table
│   ├── TransMorph/
│   │   ├── infer_TransMorph.py / _Bayes / _bspl / _diff   # IXI inference (writes Dice CSV)
│   │   ├── train_*.py, losses.py, utils.py
│   │   ├── data/                 # IXI Dataset classes + transforms
│   │   └── models/               # TransMorph*.py, configs_*.py, transformation.py
│   ├── Baseline_Transformers/    # CoTr, PVT, nnFormer, ViT-V-Net (not needed)
│   ├── Baseline_registration_methods/  # VoxelMorph, CycleMorph, MIDIR (not needed)
│   ├── Results/                  # authors' per-case CSVs (Dice, % |J|<=0) -> reference
│   ├── analysis.py, analysis_trans.py   # mean/std tables + boxplots from Results/*.csv
│   └── Anatomical_Structures.md
├── OASIS/
│   ├── TransMorph_on_OASIS.md
│   ├── TransMorph/
│   │   ├── submit_TransMorph.py  # inference -> displacement fields for Learn2Reg submission
│   │   ├── train_TransMorph.py, losses.py, utils.py
│   │   ├── data/                 # OASIS Dataset classes (.pkl: image, image, seg, seg)
│   │   └── models/
│   ├── evaluation.py             # Learn2Reg-style metrics (Dice, jacobian_determinant, HD95)
│   └── surface_distance/         # HD95 implementation
├── TransMorph_affine/, Docker/   # not needed
└── PreprocessingMRI.md           # FreeSurfer preprocessing (explains how IXI was prepared)
```

Checkpoints go in directories **named exactly as the infer script expects**, e.g.

```
IXI/TransMorph/experiments/TransMorph_ncc_1_diffusion_1/
IXI/TransMorph/experiments/TransMorphBayes_ncc_1_diffusion_1/
IXI/TransMorph/experiments/TransMorphDiff/
IXI/TransMorph/experiments/TransMorphBSpline_ncc_1_diffusion_1/
OASIS/TransMorph/experiments/TransMorph_ncc_1_dsc_1_diffusion_1/
OASIS/TransMorph/experiments/TransMorphLarge_ncc_1_dsc_1_diffusion_1/
```

## 7. How to reproduce

### 7.1 Environment
1. Install Python 3.8+ and a CUDA-enabled PyTorch (GPU strongly recommended; the model is 3D on 160×192×224 volumes). On this Windows machine `python` is not installed yet — install it (or use conda) first.
2. Clone the official repo (outside or beside this repo, e.g. `third_party/TransMorph/`) and install:
   ```bash
   pip install -r requirements.txt
   pip install nibabel scipy pandas matplotlib tensorboard   # used by infer/eval/analysis scripts
   ```
3. Record versions (`python --version`, `torch.__version__`, CUDA, GPU) — needed for the reproducibility discussion in Task 4.

### 7.2 IXI (atlas-to-patient)
1. Download the IXI data (Google Drive link in the IXI page) → `IXI_data/{Train,Val,Test}/*.pkl` and `IXI_data/atlas.pkl`. Each `.pkl` = `(image, label)`, shape 160×192×224.
2. Download the weights; place them as in §6.
3. In `IXI/TransMorph/infer_TransMorph.py` set
   ```python
   atlas_dir = 'Path_to_IXI_data/atlas.pkl'
   test_dir  = 'Path_to_IXI_data/Test/'    # the script defaults to Val/ -> change it
   ```
   and the GPU index at the bottom (`GPU_iden = 0`). Check `model_folder` matches the checkpoint folder.
4. Run (from the model directory, because `experiments/` is a relative path):
   ```bash
   cd IXI/TransMorph
   python -u infer_TransMorph.py
   ```
   Output: CSV with per-case, per-structure Dice in `IXI/TransMorph/Quantitative_Results/`.
5. Copy the CSV into `IXI/Results/` and run `python -u IXI/analysis.py` for mean ± std, % |J| ≤ 0 and boxplots.
6. Official scripts only write metrics; **we must add code to save the displacement field (`.npy`/`.nii.gz`) and warped images** for Task 2/4.

### 7.3 OASIS (inter-patient, Learn2Reg Task 03)
1. Download the OASIS `.pkl` data (Google Drive link in the OASIS page). Each pair `.pkl` loads as `x, y, x_seg, y_seg` (moving, fixed, and their segmentations).
2. Put weights in the two `experiments/` folders (§6).
3. Edit `OASIS/TransMorph/submit_TransMorph.py`: `test_dir`, `save_dir`, `model_folder`, model config. Defaults are the author's `D:/DATA/...` paths and `TransMorph-Large`; for plain TransMorph use `CONFIGS_TM['TransMorph']` and the `TransMorph_ncc_1_dsc_1_diffusion_1` folder.
4. **Known pitfalls in that script:**
   - `GPU_iden = 1` is hard-coded → change to `0` on a single-GPU machine.
   - It saves flows **downsampled by 0.5 (3×80×96×112, float16, `.npz`)** for the challenge format — for our own Dice/Jacobian evaluation and visualization compute the **full-resolution** flow (160×192×224) instead and say so in the report.
   - The `reg_model` is created with `'nearest'` interpolation but not used in this script; for warping labels in our evaluation choose interpolation explicitly and report it (the IXI page notes labels are warped with trilinear interpolation, not nearest).
   - It does not compute Dice/SDlogJ/HD95. Use `OASIS/evaluation.py` (adapt its hard-coded paths) or reimplement with `utils.py` + `surface_distance/`. Official test-set numbers are only available via the Learn2Reg server; we evaluate on whichever split has labels locally (state clearly which).
5. The OASIS weights are named `ncc_1_dsc_1_diffusion_1`, and `OASIS/TransMorph/train_TransMorph.py` confirms the loss is **NCC + Dice loss (on the segmentations) + diffusion**, with 36 classes, trained on `OASIS/All/` and validated on `OASIS/Test/`. The paper, in contrast, states that the (JHU) inter-patient brain task used MSE + diffusion and that segmentations were used for XCAT-to-CT only. So the OASIS model is weakly supervised — relevant to Task 1 ("unsupervised") and a documentation inconsistency to mention in Task 4. IXI models use NCC + diffusion only.

### 7.4 Cross-dataset (Task 3) — things to check
- Shapes: both pipelines use 160×192×224, so no resizing should be needed (verify by loading the data).
- Intensity normalization: IXI is in [0,1]; verify OASIS range and match if needed (document).
- Protocol: IXI model expects (moving = subject, fixed = atlas); OASIS model was trained on subject-subject pairs. Decide and document how pairs are formed in each direction (e.g. IXI-model on OASIS pairs; OASIS-model on IXI subject→atlas).
- Labels: IXI has 30 structures, OASIS has its own label set — build an explicit mapping and report Dice only on structures that map reliably.
- Use the **same** Jacobian implementation for both datasets (e.g. the central-difference version in `OASIS/evaluation.py`), otherwise % |J| ≤ 0 is not comparable.

### 7.5 Bonus
IXI has public weights for Bayes / diff / bspl: use `infer_TransMorph_{Bayes,bspl,diff}.py` the same way as 7.2. OASIS only provides TransMorph / TransMorph-Large.

## 8. Suggested repo layout for our work

```
.
├── README.md
├── third_party/TransMorph/       # clone of the official repo (do not commit weights/data)
├── data/                         # IXI_data/, OASIS_data/ (git-ignored)
├── weights/                      # git-ignored
├── scripts/                      # our modified infer / eval / cross-dataset scripts
└── outputs/
    └── ixi/, oasis/, oasis2ixi/, ixi2oasis/   # per-case flows (.npy), warped images, metrics CSV
```

Add `data/`, `weights/`, `outputs/` and large files to `.gitignore`.

## 9. Interfaces between team members

agree on:
- one CSV per experiment with columns `case_id, structure, dice` plus a per-case `pct_nonpos_jac` (and SDlogJ / HD95 for OASIS);
- saved per-case displacement fields and warped moving images (same file naming across experiments);
- fixed random seed / identical case lists for the four experiments: `ixi`, `oasis`, `oasis2ixi`, `ixi2oasis`.