# AdaFLUX-LoRA: Federated Adaptive LoRA with FLUX-Style Clustering

> **Replication Package — Study 3**
>
> This repository contains the full source code, configuration, experiment runner, analysis notebooks, and pre-computed results for reproducing the experiments presented in Study 3 of the thesis.

---

## Overview

AdaFLUX-LoRA is a federated fine-tuning framework that combines:

- **FLUX-style client descriptors** — data and gradient statistics for characterising each client
- **Dynamic clustering** of clients based on descriptors (DBSCAN)
- **Cluster-wise LoRA aggregation** (Clustered Federated Learning)
- **AdaLoRA-style rank adaptation** inside LoRA modules
- **Routing for unseen clients** based on learned clusters

The codebase is built on top of **Flower**, **PEFT**, and **Transformers**, and evaluates four federated strategies on CIFAR-10 under three data-heterogeneity regimes (IID, Medium non-IID, High non-IID):

| Strategy | Description |
|---|---|
| `FL_FullFT` | Full fine-tuning (all parameters) |
| `FL_LoRA` | Standard LoRA adapters |
| `FL_AdaLoRA` | Adaptive-rank LoRA |
| `FL_AdaFLUX_LoRA` | **Proposed** — AdaFLUX-LoRA with clustering |

---

## Repository Structure

```text
.
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore
│
├── config.py                          # Global config loader
├── config/
│   └── config.yaml                    # Experiment hyperparameters
│
├── src/                               # Core source code
│   ├── __init__.py
│   ├── client.py                      # Flower client (AdaFLUX-LoRA)
│   ├── generic_client.py              # Generic FL client
│   ├── server_adaflux_lora_cluster.py # Flower server with clustering
│   ├── fedseq_adaflux_lora.py         # Sequential local FL simulation
│   ├── run_all_experiments.py         # Orchestrator for all experiments
│   ├── models.py                      # Dataset & model helpers (ViT)
│   ├── router.py                      # FLUXRouter for test-time routing
│   ├── utils.py                       # Plotting, seeding, GPU utils
│   ├── logging_utils.py              # TensorBoard logger
│   └── visualize_clusters.py         # Cluster embedding visualisation
│
├── tools/
│   └── make_splits.py                 # Data partitioning script
│
├── Run_All_Experiments.ipynb          # Main notebook to run all experiments
├── Analysis/
│   └── AdaFLUX_JS_Divergence_ipynb.ipynb  # Post-hoc JS divergence analysis
│
└── result/                            # Pre-computed experiment results
    ├── grand_summary.json             # Aggregated metrics (all scenarios)
    ├── iid/                           # IID scenario
    │   ├── FL_FullFT/history.json
    │   ├── FL_LoRA/history.json
    │   ├── FL_AdaLoRA/history.json
    │   └── FL_AdaFLUX_LoRA/history.json
    ├── medium/                        # Medium non-IID scenario
    │   └── ... (same structure)
    ├── high/                          # High non-IID scenario
    │   └── ... (same structure)
    ├── convergence_accuracy.png
    ├── convergence_f1.png
    ├── results_bar_chart.png
    ├── communication_efficiency.png
    ├── data_heterogeneity.png
    ├── data_distribution_stacked.png
    ├── per_class_accuracy.png
    ├── per_client_comparison.png
    └── adaflux_similarity.png
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- CUDA-capable GPU recommended (experiments were run on Google Colab with GPU)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/AdaFLUX-LoRA-ReplicationPackage.git
cd AdaFLUX-LoRA-ReplicationPackage

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the Experiments

**Option A — Jupyter Notebook (recommended)**

Open `Run_All_Experiments.ipynb` in Jupyter or Google Colab and execute all cells. This notebook runs every strategy under every heterogeneity scenario and produces the result files.

**Option B — Command line**

```bash
python -m src.run_all_experiments
```

### Configuration

All hyperparameters are centralized in `config/config.yaml`. Key settings:

| Parameter | Default | Description |
|---|---|---|
| `dataset.name` | CIFAR10 | Dataset |
| `dataset.num_clients` | 10 | Number of FL clients |
| `federated.rounds` | 5 | Communication rounds |
| `model.lora_r` | 8 | LoRA rank |
| `training.local_epochs` | 1 | Local training epochs |
| `clustering.algorithm` | dbscan | Clustering method |

---

## Pre-Computed Results

The `result/` directory contains all outputs from the completed experiments so that figures and tables in the thesis can be reproduced without re-running training. Each scenario sub-folder (`iid/`, `medium/`, `high/`) contains per-strategy `history.json` files with round-by-round metrics. The `grand_summary.json` file provides the final aggregated metrics across all scenarios and strategies.

### Analysis

The `Analysis/AdaFLUX_JS_Divergence_ipynb.ipynb` notebook performs post-hoc Jensen-Shannon divergence analysis on the results.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
