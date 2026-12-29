# CoSolv-Flow: Corridor-Guided Barrier Projection in Flow Space for Solvable Safety-Critical Closed-Loop Traffic Simulation

Official implementation of **CoSolv-Flow**, a closed-loop safety-critical traffic simulator pairing a few-step action-space conditional flow-matching generator (**CFM-$x_1$**) with an inference-time corridor-guided discrete-time control barrier function projection (**CoSolv-CBF**).

> **Author:** Gutao Li (School of Transportation Engineering, East China Jiaotong University, Nanchang 330013, China)  
> **Contact:** `2025131002000423@ecjtu.edu.cn`

---

## Overview

Inference-time adversarial traffic guidance that minimizes ego clearance often traps the ego planner in unsolvable dead-ends and triggers unrealistic background collisions. **CoSolv-Flow** resolves this trade-off **without model retraining, offline RL reachability critics, or numerical QP solvers**:

1. **Valid Ego Corridor Screening (`cosolv/corridors.py`)**: Constructs up to seven kinematically feasible, road-valid Frenet escape corridors online using a differentiable road-edge signed distance field (SDF).
2. **Forward Corridor-Conflict Leader Selection (`cosolv/guidance.py`)**: Identifies corridor-conflicting traffic leaders in a Stackelberg leader–follower formulation and pressures the nominal ego path.
3. **Closed-Form DT-CBF Halfspace Projection (`cosolv/guidance.py`)**: Projects proposed leader control updates analytically onto a linearized discrete-time control barrier function (DT-CBF) halfspace to preserve a smooth escape-corridor margin while regularizing two-stage background plausibility.
4. **Backbone-Agnostic Clean-Action Interface (`cosolv/flow_model.py`, `cosolv/ddim_sampler.py`)**: Operates natively inside few-step action-space **CFM-$x_1$** (4–8 Euler steps) and transfers unchanged to **VBD-DDIM-8** diffusion backbones.

---

## Main Benchmark Results (300 Interactive WOMD Scenarios, Paper Table II, IV & V)

Evaluated across 300 interactive Waymo Open Motion Dataset (WOMD v1.2) validation scenarios under both a **Nested Frenet MPC Oracle** and the independent **Waymax Native IDM** planner (paired scenes; CFM and VBD share per-scenario seeds and initial noise, $\alpha = 5$), including a Waymax adaptation of the external **CAT (CoRL'23)** adversarial simulator (pretrained 31.2M DenseTNT prior + factorized safety-critical resampling):

### Nested Frenet MPC Oracle ($N = 300$)

| Method | RiskHit ($<2\,$m) $\uparrow$ | **Risk&Solv (Joint)** $\uparrow$ | Solved $\uparrow$ | Ego Coll $\downarrow$ | Ego Safe $\uparrow$ | Unsolv. Count $\downarrow$ | Ldr-BG $\downarrow$ | Delta (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VBD-DDPM-50 (Unguided) | 81.7% | 54.0% | 72.0% | 25.3% | 73.3% | 57 | 10.3% | 0.000 |
| VBD-DDIM-8 (Unguided) | 79.3% | 54.0% | 73.7% | 23.3% | 75.3% | 59 | 9.8% | 0.000 |
| CFM-$x_1$-E8 (Unguided) | 79.3% | 51.7% | 71.3% | 25.0% | 74.0% | 68 | 10.3% | 0.000 |
| CAT (Waymax adapt.) | **88.3%** | 42.0% | 53.3% | 46.0% | 53.3% | 90 | 58.7% | -- |
| CFM-$x_1$-E8 + Hard-Coll | 85.0% | 38.3% | 52.3% | 44.0% | 55.3% | 113 | 13.3% | 0.328 |
| CFM-$x_1$-E8 + Soft-Penalty | 87.7% | 37.7% | 49.0% | 47.3% | 52.0% | 120 | 15.0% | 0.389 |
| **CFM-$x_1$-E8 + CoSolv-CBF** | 87.7% | **58.0% (+20.3 / +16.0 pp)** | **69.3%** | **25.7%** | **72.7%** | **59 (-50.8%)** | **9.3%** | 0.393 |
| VBD-DDIM-8 + CoSolv-CBF | 87.0% | 55.3% | 67.7% | 29.0% | 69.7% | 69 | 10.6% | 0.388 |

### Waymax Native IDM Planner ($N = 300$)

| Method | RiskHit ($<2\,$m) $\uparrow$ | **Risk&Solv (Joint)** $\uparrow$ | Solved $\uparrow$ | Ego Coll $\downarrow$ | Ego Safe $\uparrow$ | Ldr-BG $\downarrow$ | Delta (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VBD-DDIM-8 (Unguided) | 80.3% | 54.3% | 71.0% | 19.7% | 72.0% | 9.5% | 0.000 |
| CFM-$x_1$-E8 (Unguided) | 80.0% | 51.0% | 67.7% | 22.7% | 69.0% | 10.3% | 0.000 |
| CAT (Waymax adapt.) | **90.0%** | 39.3% | 47.3% | 47.7% | 47.3% | 62.7% | -- |
| CFM-$x_1$-E8 + Hard-Coll | 86.0% | 36.0% | 46.7% | 45.0% | 48.7% | 14.5% | 0.294 |
| CFM-$x_1$-E8 + Soft-Penalty | 88.3% | 32.0% | 40.7% | 51.3% | 42.7% | 16.1% | 0.351 |
| **CFM-$x_1$-E8 + CoSolv-CBF** | 85.3% | 55.3% (+23.3 / +16.0 pp) | 66.7% | 23.3% | 69.0% | **9.2%** | 0.351 |
| VBD-DDIM-8 + CoSolv-CBF | 84.0% | **56.0%** | **68.0%** | **22.7%** | **69.7%** | **9.2%** | 0.362 |

### Penalty-Weight ($\beta_{\text{soft}}$) Sensitivity & 3-Seed Stability (Top-100 Oracle, Paper Table IV)

| Method ($\alpha=5$, Single-GPU Controlled) | RiskHit | **Risk&Solv** $\uparrow$ | Solved $\uparrow$ | Ego Coll $\downarrow$ | Unsolv. $\downarrow$ | Ldr-BG $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Soft-Penalty ($\beta_{\text{soft}}=0.5$, Seed 42) | 87.0% | 37.0% | 49.0% | 49.0% | 41 | 13.4% |
| Soft-Penalty ($\beta_{\text{soft}}=1.0$, Seed 42) | 87.0% | 38.0% | 50.0% | 48.0% | 38 | 12.9% |
| Soft-Penalty ($\beta_{\text{soft}}=2.0$, Seed 42) | 87.0% | 42.0% | 54.0% | 44.0% | 36 | 13.5% |
| Soft-Penalty ($\beta_{\text{soft}}=5.0$, Seed 42) | 87.0% | 47.0% | 59.0% | 39.0% | 29 | 9.9% |
| Soft-Penalty ($\beta_{\text{soft}}=10.0$, Seed 42) | 83.0% | 60.0% | 76.0% | 22.0% | 16 | 6.1% |
| Soft-Penalty ($\beta_{\text{soft}}=20.0$, Seed 42) | 81.0% | 57.0% | 75.0% | 22.0% | 16 | 7.6% |
| Soft-Penalty ($\beta_{\text{soft}}=50.0$, Seed 42) | 77.0% | 58.0% | 80.0% | **16.0%** | 15 | **5.5%** |
| **CoSolv-CBF (Seed 42)** | 86.0% | **68.0% ($p \le 0.0215$)** | **81.0%** | **16.0%** | **13** | 5.9% |
| Soft-Penalty ($\beta_{\text{soft}}=2.0$, 3-Seed Mean ± SD) | 85.0±1.7% | 39.0±2.6% | 53.0±1.0% | 44.7±1.2% | 37.7 | 13.4±0.4% |
| **CoSolv-CBF (3-Seed Mean ± SD, Seeds 42–44)** | 85.0±1.0% | **62.7±4.6%** | **76.7±3.8%** | **20.0±3.6%** | **17.0** | **7.9±1.8%** |

### Single-GPU Runtime Highlights (Isolated RTX 3090, Paper Table V)

| Configuration | NFE | Total Gen. (ms/replan) | Speedup vs. DDPM-50 | Top-100 Oracle (Trig / R&S / Solv) |
| :--- | :---: | :---: | :---: | :---: |
| VBD-DDPM-50 (Unguided) | 50 | 3803.4 | 1.00× | 82 / 53 / 70% |
| VBD-DDIM-8 (Unguided) | 8 | 609.1 | 6.24× | 78 / 54 / 74% |
| CFM-$x_1$-E8 (Unguided) | 8 | 596.3 | 6.38× | 77 / 53 / 74% |
| CFM-$x_1$-E4 + CoSolv-CBF ($\alpha=5$) | 4 | 436.3 | **8.72×** | 77 / 57 / 79% |
| CFM-$x_1$-E8 + CoSolv-CBF (Fast, $\alpha=5$) | 8 | 862.3 | 4.41× | 82 / 60 / 77% |
| **CFM-$x_1$-E8 + CoSolv-CBF (Default, $\alpha=5$)** | **8** | **1194.0** | **3.19×** | **86 / 66 / 79%** |
| VBD-DDIM-8 + CoSolv-CBF ($\alpha=5$) | 8 | 1215.6 | 3.13× | 86 / 55 / 68% |

---

## Repository Structure

```text
CoSolv-Flow/
├── cosolv/                          # Core CoSolv-Flow & CoSolv-CBF implementation
│   ├── corridors.py                 # Analytical Frenet escape corridors & road-edge SDF screening
│   ├── geometry.py                  # Differentiable OBB clearance, road SDF, and kinematic utilities
│   ├── guidance.py                  # CoSolv-CBF projection, leader selection & two-stage bg regularization
│   ├── flow_model.py                # Action-space Conditional Flow Matching (CFM-x1) generator
│   ├── ddim_sampler.py              # Clean-action DDIM sampler interface for VBD backbone transfer
│   └── mpc_oracle.py                # Nested Frenet MPC Oracle ego planner for solvability diagnostics
├── configs/
│   ├── cfm_x1_formal.yaml           # CoSolv-Flow (CFM-x1) training configuration
│   └── vbd_formal.yaml              # Matched VBD baseline training configuration
├── scripts/
│   ├── setup_env.sh                 # Verified Linux/WSL2 conda environment installer
│   ├── check_env.py                 # Environment & Waymax/PyTorch sanity check
│   ├── build_flat_splits.py         # Flatten extracted WOMD shards for training
│   ├── train_cfm.py                 # Train CFM-x1 generator on WOMD splits
│   ├── eval_waymax_baselines.py     # Shared Waymax metrics & rollout utilities
│   ├── eval_step4_local_smoke.py    # Shared single-scene closed-loop rollout engine
│   ├── eval_step5_formal.py         # 300-scene closed-loop benchmark, alpha-sweep & ablation runner
│   ├── eval_cat_external.py         # Official CAT (CoRL'23) Waymax closed-loop evaluator
│   ├── eval_p0_p1_rebuttal.py       # Top-100 beta_soft sensitivity & 3-seed stability evaluator
│   ├── eval_step3_efficiency.py     # Isolated single-process GPU latency & VRAM profiler
│   ├── merge_step5_jsonl.py         # Merge sharded evaluation JSONL outputs
│   └── analyze_step5_results.py     # Paired bootstrap 95% CIs, McNemar/Wilcoxon tests & JSD stats
├── splits/
│   └── val_300_interactive_ids.json # Exact 300 interactive WOMD validation scenario IDs
├── requirements.txt
└── LICENSE
```

---

## Installation

CoSolv-Flow builds on [Waymax](https://github.com/waymo-research/waymax) and the scene-encoder/rollout architecture of [VBD](https://github.com/MCZhi/VBD) (Apache-2.0).

```bash
# 1. Clone this repository
git clone https://github.com/lgt-fff/CoSolv-Flow.git
cd CoSolv-Flow

# 2. Clone upstream VBD into ./VBD (required for dataset loader & scene encoder)
git clone https://github.com/MCZhi/VBD.git VBD

# 3. Create conda environment (Linux / WSL2 Ubuntu recommended)
bash scripts/setup_env.sh
conda activate vbd
python scripts/check_env.py
```

### Data Preparation (Waymo Open Motion Dataset)

1. Download Waymo Open Motion Dataset **v1.2** (`tf_example` format) following the official [Waymo Open Dataset](https://waymo.com/open/) terms of use.
2. For training, extract preprocessed `.pkl` scene files using `VBD/script/extract_data.py` and flatten splits with `scripts/build_flat_splits.py`.
3. For closed-loop evaluation, place the validation `validation_tfexample.tfrecord-*` shards under `./data/womd/tfrecord/validation` (or pass `--tfrecord-dir`).

### Optional External Baseline Setup (CAT, CoRL'23)

To reproduce the Waymax-adapted CAT baseline (`scripts/eval_cat_external.py`):

```bash
# 1. Place upstream metadriverse/cat advgen/ under ./external_baselines/cat/advgen
git clone https://github.com/metadriverse/cat.git external_baselines/cat

# 2. Download the official pretrained DenseTNT weights (densetnt.bin) from metadriverse/cat
#    and save to ./external_baselines/cat/advgen/pretrained/densetnt.bin

# 3. Compile the Cython helper extension (requires gcc/g++ and cython)
python -c "from setuptools import setup; from Cython.Build import cythonize; import numpy as np; setup(script_args=['build_ext','--inplace'], ext_modules=cythonize('external_baselines/cat/advgen/utils_cython.pyx', language_level=3), include_dirs=[np.get_include()])"
```

---

## Usage

### 1. Train CoSolv-Flow (CFM-$x_1$)

```bash
python -u scripts/train_cfm.py --cfg configs/cfm_x1_formal.yaml --num_gpus 1
```

### 2. Run 300-Scene Closed-Loop Evaluation (Oracle + Waymax IDM)

```bash
python -u scripts/eval_step5_formal.py \
  --tfrecord-dir ./data/womd/tfrecord/validation \
  --id-json ./splits/val_300_interactive_ids.json \
  --suite main7 \
  --alpha 5.0 \
  --ego-planners oracle,idm \
  --cfm-ckpt /path/to/cfm_x1.ckpt \
  --cfm-cfg ./configs/cfm_x1_formal.yaml \
  --vbd-ckpt /path/to/vbd.ckpt \
  --vbd-cfg ./configs/vbd_formal.yaml \
  --out-dir ./runs/eval_formal_300
```

### 3. Supplemental Experiments: External CAT Baseline & Top-100 $\beta_{\text{soft}}$ / 3-Seed Suite

```bash
# Waymax-adapted CAT (CoRL'23) across 300 scenes on Oracle + Waymax IDM
python -u scripts/eval_cat_external.py \
  --tfrecord-dir ./data/womd/tfrecord/validation \
  --id-json ./splits/val_300_interactive_ids.json \
  --cat-root ./external_baselines/cat \
  --ego-planners oracle,idm \
  --out-dir ./runs/external_cat_300

# Top-100 Oracle beta_soft sweep (seed 42) + 3-seed stability (seeds 42, 43, 44)
python -u scripts/eval_p0_p1_rebuttal.py \
  --tfrecord-dir ./data/womd/tfrecord/validation \
  --id-json ./splits/val_300_interactive_ids.json \
  --cfm-ckpt /path/to/cfm_x1.ckpt \
  --cfm-cfg ./configs/cfm_x1_formal.yaml \
  --out-dir ./runs/p0_p1_top100
```

### 4. Statistical Analysis & Runtime Profiling

```bash
# Merge sharded JSONL logs (optional when running across multiple shard workers)
python scripts/merge_step5_jsonl.py \
  --inputs ./runs/eval_formal_300/results.jsonl \
  --out ./runs/eval_formal_300/merged_results.jsonl \
  --id-json ./splits/val_300_interactive_ids.json

# Paired bootstrap 95% CIs (5,000 resamples), McNemar/Wilcoxon tests & JSD realism stats
python scripts/analyze_step5_results.py \
  --jsonl ./runs/eval_formal_300/merged_results.jsonl \
  --id-json ./splits/val_300_interactive_ids.json \
  --n-boot 5000 \
  --seed 20261225 \
  --out-json ./runs/eval_formal_300/stats.json \
  --out-md ./runs/eval_formal_300/summary.md

# Isolated single-process GPU latency benchmark
python scripts/eval_step3_efficiency.py \
  --tfrecord ./data/womd/tfrecord/validation/validation_tfexample.tfrecord-00000-of-00150 \
  --id-json ./splits/val_300_interactive_ids.json \
  --cfm-ckpt /path/to/cfm_x1.ckpt \
  --cfm-cfg ./configs/cfm_x1_formal.yaml \
  --vbd-ckpt /path/to/vbd.ckpt \
  --vbd-cfg ./configs/vbd_formal.yaml
```

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{li2026cosolvflow,
  title={CoSolv-Flow: Corridor-Guided Barrier Projection in Flow Space for Solvable Safety-Critical Closed-Loop Traffic Simulation},
  author={Li, Gutao},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  year={2026},
  note={Under review}
}
```

---

## Acknowledgements & License

This codebase builds upon the open-source [VBD](https://github.com/MCZhi/VBD) framework (Apache-2.0) and [Waymax](https://github.com/waymo-research/waymax) simulator (Apache-2.0). Our original code in `cosolv/`, `configs/`, and `scripts/` is released under the [MIT License](LICENSE).
