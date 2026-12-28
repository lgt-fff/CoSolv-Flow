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

## Main Benchmark Highlights (300 Interactive WOMD Scenarios)

Evaluated across 300 interactive Waymo Open Motion Dataset (WOMD) validation scenarios under both a **Nested Frenet MPC Oracle** and the independent **Waymax Native IDM** planner (paired initial noise, $\alpha = 5$):

| Configuration | Backbone NFE | Oracle *Risk&Solv* (%) | Oracle Dead-Ends | IDM *Risk&Solv* (%) | Leader-Window BG Overlap (%) | Gen. Speedup vs. DDPM-50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| VBD-DDPM-50 (Unguided) | 50 | 45.7 | 127 | 31.3 | 5.6 | 1.00× |
| VBD-DDIM-8 (Unguided) | 8 | 47.7 | 110 | 32.0 | 5.6 | 6.24× |
| CFM-$x_1$-E8 (Unguided) | 8 | 47.0 | 115 | 31.7 | 5.7 | 6.38× |
| CFM-$x_1$-E8 + Soft-Penalty ($\alpha=5$) | 8 | 44.3 | 120 | 32.0 | 15.0–16.1 | 3.61× |
| **CFM-$x_1$-E8 + CoSolv-CBF ($\alpha=5$)** | **8** | **64.7 (+20.3 pp)** | **59 (-50.8%)** | **55.3 (+23.3 pp)** | **9.2–9.3** | **3.19×** |
| VBD-DDIM-8 + CoSolv-CBF ($\alpha=5$) | 8 | 56.3 | 89 | 49.0 | 9.2–10.3 | 3.13× |
| CFM-$x_1$-E4 + CoSolv-CBF ($\alpha=5$, Fast 4-step) | 4 | 57.0 *(Top-100)* | — | — | — | **8.72×** |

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
│   ├── eval_step5_formal.py         # 300-scene closed-loop benchmark & ablation runner
│   ├── eval_step3_efficiency.py     # Isolated single-process GPU latency & VRAM profiler
│   ├── eval_waymax_baselines.py     # Native Waymax baseline evaluation helper
│   ├── merge_step5_jsonl.py         # Merge sharded evaluation JSONL outputs
│   └── analyze_step5_results.py     # Paired bootstrap CIs, McNemar/Wilcoxon tests & JSD stats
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

1. Download Waymo Open Motion Dataset v1.1 (`tf_example` format) following the official [Waymo Open Dataset](https://waymo.com/open/) terms of use.
2. Extract preprocessed `.pkl` scene files using `VBD/script/extract_data.py` and flatten splits with `scripts/build_flat_splits.py`.
3. Update `train_data_path` and `val_data_path` in `configs/cfm_x1_formal.yaml` if your data directory differs from `./data/womd/processed/`.

---

## Usage

### 1. Train CoSolv-Flow (CFM-$x_1$)

```bash
python -u scripts/train_cfm.py --cfg configs/cfm_x1_formal.yaml --num_gpus 1
```

### 2. Run 300-Scene Closed-Loop Evaluation (Oracle + Waymax IDM)

```bash
python -u scripts/eval_step5_formal.py \
  --cfm-ckpt /path/to/cfm_x1.ckpt \
  --vbd-ckpt /path/to/vbd.ckpt \
  --val-dir ./data/womd/processed/val \
  --split-json ./splits/val_300_interactive_ids.json \
  --ego-planners oracle,idm \
  --out-dir ./runs/eval_formal_300
```

### 3. Statistical Analysis & Runtime Profiling

```bash
# Paired bootstrap 95% CIs, McNemar/Wilcoxon tests, and JSD realism metrics
python scripts/analyze_step5_results.py --in-dir ./runs/eval_formal_300

# Isolated GPU latency benchmark
python scripts/eval_step3_efficiency.py --cfm-ckpt /path/to/cfm_x1.ckpt --vbd-ckpt /path/to/vbd.ckpt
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
