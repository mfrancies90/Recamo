# ReCamo: Reconstruction-Aware Camouflage Attacks on Self-Supervised Graph-Based Network Intrusion Detection

This repository contains the code and aggregate result tables for the study of
reconstruction-aware camouflage (ReCamo) attacks against GraphIDS, a
self-supervised graph neural network intrusion detector, together with
label-free defenses and their adaptive attacks.

## What the attack does

In GraphIDS the anomaly score of a flow is almost entirely determined by its two
endpoint hosts (the host-pair property). ReCamo exploits this by injecting copies
of real benign records at a small set of controlled hosts and victims, under a
total injection budget, so that the embeddings of the targeted host pairs move
below the detection threshold. The targeted malicious flows are hidden without
being modified, and the injected flows are themselves benign, so they are rarely
flagged.

The study covers white-box, gray-box and black-box knowledge settings, a set of
injection baselines, two label-free defenses (source normalization and a
coordinate-wise median aggregation), adaptive attacks against both defenses, and
a transfer study to four comparison detectors.

## Repository contents

| Path | Description |
|---|---|
| `recamo_pipeline.py` | Full pipeline, Phases 0 to 10 (data, training, threat model, attacks, defenses, evaluation), exported from the research notebook. |
| `results_aggregate/` | Aggregate result tables (CSV) across seeds, protocols and datasets. |
| `requirements.txt` | Python dependencies. |
| `LICENSE` | MIT license. |

### Aggregate tables

| File | Contents |
|---|---|
| `agg_clean_defenses.csv` | Clean performance of GraphIDS and the two defended variants. |
| `agg_attack_efficiency.csv` | Injection needed for an ASR of at least 0.9, with new alerts. |
| `agg_worst_case_overall.csv` | Worst-case ASR over any attack within a budget. |
| `agg_worst_case_by_family.csv` | Worst-case ASR broken down by attack family. |
| `agg_generality.csv` | Host-pair variance share and transfer across detectors. |
| `agg_efficiency_robustness.csv` | Stability of the efficiency result across target draws and placements. |
| `agg_headline_cross_dataset.csv` | Cross-dataset headline ASR table. |
| `agg_seed_audit.csv` | Number of seeds available per setting. |
| `run_inventory.csv` | Inventory of the completed runs. |

## Target detector and data

The target detector is the official GraphIDS implementation (Guerra et al.,
NeurIPS 2025), trained with the released configuration. The experiments use the
NetFlow version three datasets of the University of Queensland, derived from
UNSW-NB15 and CSE-CIC-IDS2018, available from the UQ NIDS datasets page. The data
are not redistributed here; the pipeline downloads and prepares them.

## Running

1. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Set the configuration block at the top of `recamo_pipeline.py` (dataset,
   seeds, protocols). A single Tesla T4 GPU is sufficient.

3. For a first pipeline test, set `SMOKE_TEST = True`, which runs the whole
   pipeline on 5% of the data with 3 epochs, then set it back to `False` for the
   full run.

Every heavy step writes its output and is skipped when that output already
exists, so a run resumes after an interruption.

## Reproducibility

The experiments were run with Python 3.13, PyTorch 2.14 and PyTorch Geometric
2.7 on a single Tesla T4 GPU. The differentiable scoring path used during the
optimization reproduces the exact detector scores on the clean UNSW-NB15 graph
with a Spearman correlation of 0.9998.

## License

Released under the MIT License. See `LICENSE`.
