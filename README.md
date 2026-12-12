# TransMorph reproduction (AIBM Mini-Project 2)

Reproduction of [TransMorph](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration)
(Chen et al., *Medical Image Analysis* 82, 102615, 2022) on two brain MRI datasets, **OASIS** (Learn2Reg 2021 Task 03,
inter-patient) and **IXI** (atlas-to-patient), plus cross-dataset generalisation. Inference only: the released
pretrained weights are used, with no training or fine-tuning.

## Layout

| Path | Content |
|---|---|
| `task2/` | In-dataset results (OASIS and IXI with their own weights): notebook and results of the Task 2 team member |
| `task3/` | Cross-dataset experiments: `tm_eval.py` (inference and metrics), `run_experiments.py`, `make_tables.py`, `check_inputs.py`, `results/` |
| `task4/` | Qualitative evaluation: `render_cases.py` (figures), `case_stats.py`, `figures/`|
| `data/`, `weights/`, `third_party/` | Datasets, weights and the official code (not tracked, see Setup) |

`task3/tm_eval.py` is the evaluation script of the Task 2 notebook; the metric and protocol code is unchanged.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe timm ml_collections natsort pystrum numpy scipy pandas matplotlib
git clone https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration.git third_party\TransMorph
git -C third_party\TransMorph checkout 6357a1d
```

The CUDA 12.8 build of PyTorch is needed for RTX 50-series GPUs; pick the matching index URL for other GPUs.
Versions used: Python 3.12, PyTorch 2.11.0, NumPy 2.5.4, SciPy 1.18.1.

Download from the official pages
([IXI](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md),
[OASIS](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/OASIS/TransMorph_on_OASIS.md))
and place the files as follows. Only the standard **TransMorph** weights are needed.

```
data/IXI_data/{Train,Val,Test}/*.pkl, data/IXI_data/atlas.pkl
data/OASIS_L2R_2021_task03/{All,Test,...}/*.pkl
weights/TransMorph_Validation_dsc0.744.pth.tar    # IXI model
weights/TransMorph_Validation_dsc0.857.pth.tar    # OASIS model
```

## Run

```powershell
.venv\Scripts\python.exe task3\check_inputs.py            # shapes and intensity ranges of both datasets
.venv\Scripts\python.exe task3\run_experiments.py         # oasis, ixi, oasis2ixi, ixi2oasis (about 25 min on an RTX 5080)
.venv\Scripts\python.exe task3\make_tables.py             # tables for Task 3 -> task3\results\tables\
.venv\Scripts\python.exe task4\render_cases.py --auto     # best / worst case of each setting -> task4\figures\
.venv\Scripts\python.exe task4\case_stats.py              # per-case displacement and image statistics
```

`run_experiments.py --smoke` runs one case per experiment as a quick check. Cross-dataset runs apply a model to the
other dataset's official protocol (IXI: atlas is the moving image and the subject the fixed image; OASIS: pair of
subjects) without any preprocessing, since both datasets are 160x192x224 with intensities in [0, 1].

## Results (mean over cases)

| Evaluation data | Weights | Dice (official) | Dice (16 common regions) | % \|J\| <= 0 |
|---|---|---|---|---|
| OASIS (19 pairs) | OASIS | 0.858 | 0.892 | 0.79 |
| OASIS (19 pairs) | IXI | 0.763 | 0.822 | 1.14 |
| IXI (115 subjects) | IXI | 0.753 | 0.757 | 1.50 |
| IXI (115 subjects) | OASIS | 0.682 | 0.690 | 1.46 |

The official Dice uses 35 labels (OASIS) and 17 merged structures (IXI) and is not comparable across datasets; the
16 common regions are computed with identical code for both. The in-dataset rows come from Task 2 and agree with the
paper and the official repository (Dice within 0.001).

## Data licences

OASIS data: see the [OASIS Data Use Agreement](http://oasis-brains.org/#access). IXI: CC BY-SA 3.0
([IXI dataset](https://brain-development.org/ixi-dataset/)). Datasets and weights are not part of this repository.
