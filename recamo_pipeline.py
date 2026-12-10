# %% [markdown]
# # Camouflage Attacks and Label-Free Defenses for Self-Supervised Graph-Based NIDS
# ## Full pipeline Phases 0-10
#
# **Target model:** GraphIDS (Guerra et al., NeurIPS 2025), official PyTorch Geometric code, pinned to a fixed commit.
# **Data:** UQ NetFlow v3 datasets (NF-UNSW-NB15-v3 first).
#
# | Phase | What it does | Main outputs (saved on Drive) |
# |---|---|---|
# | 0 | Setup: Drive, packages, repo | `GraphIDS_Research/` folder |
# | 1 | Download, EDA, splits and graphs (verified against the official code) | `data/`, `runs/<run>/splits`, `figures/`, `tables/` |
# | 2 | Train GraphIDS with the official script, then 4 baselines | `checkpoints/`, `results/clean_results.csv` |
# | 3 | Threat model, target selection, attacker capability checks | `tables/threat_model_*.csv`, `targets.json` |
# | 4 | 5 baseline attacks (Galli-style, Venturi C2x-B, C2x-M, AddNode, feature padding) against all detectors | `results/attack_results.csv`, figures |
#
# **Resume after a disconnect:** every heavy step writes its output to Drive and is skipped when that output already exists. After a disconnect, use *Runtime > Run all*; finished work is loaded, unfinished work continues (GraphIDS training resumes from its last checkpoint).
#
# **First time?** Set `SMOKE_TEST = True` in the config cell. That runs the whole pipeline on 5% of the data with 3 epochs (about 15 to 25 min on a T4). Then set it back to `False` for the real run. Smoke results go to a separate folder and never mix with real results.

# %% [markdown]
# ## Phase 0: Setup
# Runtime: *Runtime > Change runtime type > T4 GPU* (or L4/A100 on Colab Pro).

# %%
# ============================ USER CONFIG ============================
DATASET    = "NF-UNSW-NB15-v3"   # also "NF-CSE-CIC-IDS2018-v3", "NF-ToN-IoT-v3"
SEEDS      = [42]                 # paper-ready runs: [42, 43, 44]
PROTOCOLS  = ["stratified"]       # add "temporal" for the time-ordered (leakage-free) protocol
SMOKE_TEST = False                # True = 5% of data, 3 epochs, small attack grid (pipeline test)
FRACTION   = None                 # in-memory sampling by the official loader (needs the whole CSV in RAM first)
SUBSAMPLE_FRAC = None             # free-Colab path for very large datasets: build a stratified copy of this fraction ON DISK,
                                  # in chunks, so the full table is never loaded at once. Use 0.1 for NF-CSE-CIC-IDS2018-v3.
SUBSAMPLE_SEED = 42               # which random draw of the on-disk subsample to use. For the CIC sampling-robustness check,
                                  # run it again with 1 and 2: each draw gets its own run folder, so the three can be compared.

# Attack experiment grid (Phase 4)
N_TARGETS  = 500                  # malicious test flows the attacker tries to hide
K_LIST     = [1, 5, 10, 25, 50]   # injected flows per target (attack budget)
N_REPS     = 3                    # random repetitions per (attack, budget)

# Generality and robustness checks (Phases 11 and 12)
RUN_GENERALITY  = True            # Phase 11: variance-explained-by-host-pair and ReCamo transfer across all detectors
RUN_ROBUSTNESS  = True            # Phase 12: re-run ReCamo under resampled targets and placements (validates efficiency)
RUN_SECOND_DETECTOR_DIRECT = False  # Phase 11 optional and heavier: optimise ReCamo directly against the Anomal-E detector
ROBUST_TARGET_SEEDS = [42, 1, 2]  # independent resamples of the target flows for the efficiency robustness sweep
ROBUST_PLACEMENTS   = ["both", "victimOnly"]   # injection points; add "attackerOnly" for a third placement
ROBUST_BUDGETS  = None            # None = reuse the Phase 5 budget grid
ROBUST_REPS     = 2               # window repetitions per configuration in the sweep
# ======================================================================

NUM_EPOCHS_OVERRIDE = None
PATIENCE_OVERRIDE = None
if SMOKE_TEST:
    FRACTION = 0.05
    NUM_EPOCHS_OVERRIDE, PATIENCE_OVERRIDE = 3, 3
    N_TARGETS, K_LIST, N_REPS = 100, [1, 10], 1
    ROBUST_TARGET_SEEDS, ROBUST_PLACEMENTS, ROBUST_REPS = [42, 1], ["both"], 1

if SUBSAMPLE_FRAC and SMOKE_TEST:     # smoke test already shrinks the data; the on-disk subsample is not needed as well
    SUBSAMPLE_FRAC = None
SUB_SUFFIX = f"_sub{int(round(SUBSAMPLE_FRAC * 100))}s{SUBSAMPLE_SEED}" if SUBSAMPLE_FRAC else ""
RUN_TAG = DATASET + (f"_frac{FRACTION}" if FRACTION else "") + SUB_SUFFIX + ("_SMOKE" if SMOKE_TEST else "")
ATTACK_PROTOCOL, ATTACK_SEED = PROTOCOLS[0], SEEDS[0]   # model attacked in Phases 3 and 4
print("Run tag:", RUN_TAG)

# %%
import os, sys, json, time, shutil, subprocess, re, zipfile, random, warnings, pickle, gc
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/GraphIDS_Research")
    LOCAL = Path("/content/work")                 # fast local disk for per-seed working dirs
    REPO_DIR = Path("/content/GraphIDS")
else:  # local run (used for testing the notebook)
    ROOT = Path(os.environ.get("GRAPHIDS_ROOT", "./GraphIDS_Research")).resolve()
    LOCAL = Path(os.environ.get("GRAPHIDS_LOCAL", str(ROOT / "_local_work"))).resolve()
    REPO_DIR = Path(os.environ.get("GRAPHIDS_REPO", "./GraphIDS")).resolve()

RAW_DIR = ROOT / "data" / DATASET               # dataset CSV lives here (shared by all runs)
ZIP_DIR = ROOT / "data" / "zips"
PARQUET_PATH = ROOT / "data" / "parquet" / f"{DATASET}{SUB_SUFFIX}.parquet"

# Each (dataset, protocol, seed) lives in its own folder so several runs never overwrite each other.
RUN_BASE = ROOT / "runs" / RUN_TAG
RUN_DIR = RUN_BASE / f"{ATTACK_PROTOCOL}_seed{ATTACK_SEED}"

# One-time migration: an earlier flat run (RUN_BASE/checkpoints/...) is moved into its matching protocol_seed subfolder,
# so a completed run from before this change is reused, not recomputed.
if (RUN_BASE / "checkpoints").is_dir() and not RUN_DIR.exists():
    cks = list((RUN_BASE / "checkpoints").glob("GraphIDS_*_seed*.ckpt"))
    mg = re.search(r"GraphIDS_(.+)_seed(\d+)\.ckpt", cks[0].name) if cks else None
    tgt = RUN_BASE / (f"{mg.group(1)}_seed{mg.group(2)}" if mg else f"{ATTACK_PROTOCOL}_seed{ATTACK_SEED}")
    tgt.mkdir(parents=True, exist_ok=True)
    for item in list(RUN_BASE.iterdir()):
        if item.is_dir() and re.fullmatch(r".+_seed\d+", item.name):
            continue                      # already a protocol_seed subfolder
        shutil.move(str(item), str(tgt / item.name))
    print(f"Migrated earlier flat run into {tgt}")

for sub in ["cache", "splits", "configs", "checkpoints", "results", "figures", "tables", "logs", "models", "attacks"]:
    (RUN_DIR / sub).mkdir(parents=True, exist_ok=True)
for p in [RAW_DIR, ZIP_DIR, PARQUET_PATH.parent, LOCAL]:
    p.mkdir(parents=True, exist_ok=True)
print("Drive root:", ROOT)
print("Run folder:", RUN_DIR)

# %%
REPO_URL = "https://github.com/lorenzo9uerra/GraphIDS.git"
REPO_COMMIT = "2feac6a369e9acfd660b6faf7c38100d7dd13453"   # pinned for reproducibility

def sh(cmd, check=True, quiet=False):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if not quiet or r.returncode != 0:
        print("$", cmd); print((r.stdout + r.stderr)[-1500:])
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")
    return r.returncode == 0

if IN_COLAB:
    sh("pip install -q torch_geometric==2.7.0 wandb pyyaml pyarrow", quiet=True)
    import torch
    tv = ".".join(torch.__version__.split("+")[0].split(".")[:2]) + ".0"
    cu = ("cu" + torch.version.cuda.replace(".", "")) if torch.version.cuda else "cpu"
    pyg_index = f"https://data.pyg.org/whl/torch-{tv}+{cu}.html"
    print("torch", torch.__version__, "| PyG wheel index:", pyg_index)
    if not sh(f"pip install -q pyg_lib -f {pyg_index}", check=False, quiet=True):
        sh(f"pip install -q torch_sparse -f {pyg_index}", check=False, quiet=True)

if not REPO_DIR.exists():
    sh(f"git clone -q {REPO_URL} {REPO_DIR}")
sh(f"cd {REPO_DIR} && (git checkout -q {REPO_COMMIT} || (git fetch -q origin && git checkout -q {REPO_COMMIT}))", check=False, quiet=True)
print("GraphIDS commit:", subprocess.run(f"cd {REPO_DIR} && git rev-parse HEAD", shell=True, text=True, capture_output=True).stdout.strip())
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# The official loader needs a neighbour sampler backend (pyg_lib or torch_sparse)
import torch
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
try:
    _d = Data(edge_index=torch.tensor([[0, 1], [1, 0]]), edge_attr=torch.ones(2, 2), num_nodes=2)
    next(iter(LinkNeighborLoader(_d, num_neighbors=[-1], edge_label_index=_d.edge_index, batch_size=2)))
    print("Neighbour sampler: OK")
except ImportError as e:
    raise RuntimeError(
        "No pyg_lib/torch_sparse wheel for this Colab torch version. Fix: run\n"
        "  !pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128\n"
        "then Runtime > Restart session, and Run all again.") from e

# %%
import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from models.graphids import GraphIDS, SAGELayer          # official code
from utils.dataloaders import NetFlowDataset             # official code
from utils.trainers import find_threshold                 # official code

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "no GPU")
if DEVICE == "cpu" and IN_COLAB:
    print("WARNING: no GPU. Runtime > Change runtime type > GPU.")

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, path)

def load_json(path):
    return json.loads(Path(path).read_text())

def save_df(df, path, index=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=index)
    else:
        df.to_csv(tmp, index=index)
    os.replace(tmp, path)

def savefig(fig, name):
    fig.savefig(RUN_DIR / "figures" / f"{name}.png", bbox_inches="tight")
    fig.savefig(RUN_DIR / "figures" / f"{name}.pdf", bbox_inches="tight")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def free_mem():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# %% [markdown]
# ## Phase 1: Data
# ### 1.1 Download the dataset to Drive (once)
# If the automatic download fails (the UQ server sometimes shows a terms page), download the zip in your browser from the
# [UQ NIDS page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/), upload it to `GraphIDS_Research/data/zips/` on Drive,
# rename it to `<DATASET>.zip` (for example `NF-UNSW-NB15-v3.zip`), and re-run this cell.

# %%
DATA_URLS = {
    "NF-UNSW-NB15-v3":       "https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f",
    "NF-CSE-CIC-IDS2018-v3": "https://rdm.uq.edu.au/files/4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22",
    "NF-ToN-IoT-v3":         "https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4",
    "NF-UNSW-NB15-v2":       "https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848",
}
CSV_PATH = RAW_DIR / f"{DATASET}.csv"

def find_main_csv(folder):
    csvs = [p for p in Path(folder).glob("*.csv") if "feature" not in p.name.lower()]
    return max(csvs, key=lambda p: p.stat().st_size) if csvs else None

if CSV_PATH.exists():
    print("Dataset already on Drive:", CSV_PATH, f"({CSV_PATH.stat().st_size/1e9:.2f} GB)")
else:
    zip_path = ZIP_DIR / f"{DATASET}.zip"
    if not zip_path.exists():
        print("Downloading", DATASET, "... (a few minutes)")
        sh(f'wget -q --tries=3 -O "{zip_path}" "{DATA_URLS[DATASET]}"', check=False)
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        if zip_path.exists():
            zip_path.unlink()
        raise RuntimeError(
            f"Automatic download failed. Download the zip manually from\n  {DATA_URLS[DATASET]}\n"
            f"upload it to Drive as\n  {zip_path}\nand re-run this cell.")
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir():
                continue
            with z.open(m) as src, open(RAW_DIR / Path(m.filename).name, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    main_csv = find_main_csv(RAW_DIR)
    if main_csv is None:
        raise RuntimeError("No CSV found inside the zip.")
    if main_csv != CSV_PATH:
        main_csv.rename(CSV_PATH)   # the official loader expects <DATASET>/<DATASET>.csv
    print("Extracted to", CSV_PATH)

# Free-Colab path for very large datasets: replace the CSV with a stratified subsample built in chunks, so the whole table
# is never held in memory. The original stays as <DATASET>.full.csv; everything downstream (including the official loader)
# then reads the smaller file and treats it as a complete dataset (FRACTION stays None, so nothing is sampled twice).
if SUBSAMPLE_FRAC:
    # A single state file records which draw currently sits in CSV_PATH. Whenever SUBSAMPLE_SEED changes, the subsample is
    # rebuilt from the untouched full copy, so the working CSV always matches the seed of the current run and draws never mix.
    state = RAW_DIR / f".subsample_state_{int(round(SUBSAMPLE_FRAC * 100))}pct"
    full_csv = RAW_DIR / f"{DATASET}.full.csv"
    current = state.read_text().split()[0] if state.exists() else None
    if current != str(SUBSAMPLE_SEED):
        if not full_csv.exists():
            CSV_PATH.rename(full_csv)
        rng = np.random.default_rng(SUBSAMPLE_SEED); tmp = RAW_DIR / f"{DATASET}.sub.tmp.csv"
        if tmp.exists():
            tmp.unlink()
        kept = total = 0; header = True
        for chunk in pd.read_csv(full_csv, chunksize=1_000_000):
            total += len(chunk)
            part = chunk.sample(frac=SUBSAMPLE_FRAC, random_state=int(rng.integers(1 << 31)))   # uniform per chunk keeps class ratios
            part.to_csv(tmp, mode="a", header=header, index=False); header = False
            kept += len(part); del chunk, part; gc.collect()
        tmp.replace(CSV_PATH)
        state.write_text(f"{SUBSAMPLE_SEED} kept {kept} of {total} flows ({100 * kept / total:.1f}%)")
        print(f"Subsampled on disk (seed {SUBSAMPLE_SEED}): kept {kept:,} of {total:,} flows into {CSV_PATH.name}")
    else:
        print(f"Subsample for seed {SUBSAMPLE_SEED} already built:", state.read_text())

# %% [markdown]
# ### 1.2 Load, cache as Parquet, define features
# Edge features follow the official code exactly: every column except the IPs, the two timestamps (v3) and the labels.

# %%
if not PARQUET_PATH.exists():
    t0 = time.time()
    _df = pd.read_csv(CSV_PATH)
    save_df(_df, PARQUET_PATH)
    del _df; gc.collect()
    print(f"Parquet cache written in {time.time()-t0:.0f}s")

df_full = pd.read_parquet(PARQUET_PATH)
IS_V3 = "v3" in DATASET
SRC, DST, TS_START, TS_END = "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"
NON_FEATURES = [SRC, DST] + ([TS_END, TS_START] if IS_V3 else []) + ["Attack", "Label"]
EDGE_FEATS = [c for c in df_full.columns if c not in NON_FEATURES]
print(f"{len(df_full):,} flows | {len(EDGE_FEATS)} edge features")
print("Features:", ", ".join(EDGE_FEATS))

# %% [markdown]
# ### 1.3 Exploratory analysis (tables and figures saved to Drive)

# %%
eda_path = RUN_DIR / "results" / "eda_summary.json"
cls = df_full["Attack"].value_counts().rename_axis("Class").reset_index(name="Flows")
cls["Share (%)"] = (100 * cls["Flows"] / cls["Flows"].sum()).round(3)
save_df(cls, RUN_DIR / "tables" / "class_distribution.csv")
display(cls)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(cls["Class"][::-1], cls["Flows"][::-1], color=["#4C72B0" if c == "Benign" else "#C44E52" for c in cls["Class"][::-1]])
ax.set_xscale("log"); ax.set_xlabel("Number of flows (log scale)"); ax.set_title(f"{DATASET}: class distribution")
savefig(fig, "fig_class_distribution"); plt.show()

in_deg = df_full[DST].value_counts()
out_deg = df_full[SRC].value_counts()
attacker_ips_all = set(df_full.loc[df_full["Label"] == 1, SRC].unique())
victim_ips_all = set(df_full.loc[df_full["Label"] == 1, DST].unique())
nodes = pd.Index(pd.concat([df_full[SRC], df_full[DST]]).unique())
eda = {
    "dataset": DATASET, "flows": int(len(df_full)), "edge_features": len(EDGE_FEATS),
    "attack_share": float(df_full["Label"].mean()), "nodes": int(len(nodes)),
    "attack_source_ips": int(len(attacker_ips_all)), "attack_victim_ips": int(len(victim_ips_all)),
    "median_in_degree": float(in_deg.reindex(nodes, fill_value=0).median()),
    "max_in_degree": int(in_deg.max()),
    "nodes_with_zero_in_degree": int((in_deg.reindex(nodes, fill_value=0) == 0).sum()),
}
if IS_V3:
    span_h = (df_full[TS_START].max() - df_full[TS_START].min()) / 3.6e6
    eda["time_span_hours"] = float(span_h)
save_json(eda, eda_path)
print(json.dumps(eda, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, deg, name in [(axes[0], in_deg.reindex(nodes, fill_value=0), "in-degree"), (axes[1], out_deg.reindex(nodes, fill_value=0), "out-degree")]:
    v = np.sort(deg.values)[::-1]
    v = v[v > 0]
    ax.loglog(v, np.arange(1, len(v) + 1) / len(deg), marker=".", lw=0)
    ax.set_xlabel(f"Host {name} (flows)"); ax.set_ylabel("P(X ≥ x)"); ax.set_title(f"CCDF of {name}")
fig.suptitle(f"{DATASET}: host degree distributions (flow graph)")
savefig(fig, "fig_degree_ccdf"); plt.show()

if IS_V3:
    tmp = df_full[[TS_START, "Label"]].copy()
    tmp["hour"] = ((tmp[TS_START] - tmp[TS_START].min()) // 3.6e6).astype(int)
    per_h = tmp.groupby(["hour", "Label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 3))
    per_h.plot(ax=ax, logy=True, color=["#4C72B0", "#C44E52"][: per_h.shape[1]])
    ax.legend(["Benign", "Attack"][: per_h.shape[1]]); ax.set_xlabel("Hours since first flow"); ax.set_ylabel("Flows / hour")
    ax.set_title(f"{DATASET}: traffic over time")
    savefig(fig, "fig_traffic_over_time"); plt.show()
    del tmp, per_h

# %% [markdown]
# ### 1.4 Splits and graphs
# For each (protocol, seed) the **official** `NetFlowDataset` builds and caches the PyG graphs (hosts = nodes, flows = edges).
# The same split is also rebuilt here from the raw table so that later phases can inject flows in the *problem space*
# (raw NetFlow records) and rebuild the graph exactly as the official code does. A check confirms both graphs are identical.

# %%
# Rare classes (e.g. Worms on a small FRACTION) are grouped for stratification only; identical to the official split on full data
from sklearn.model_selection import train_test_split
MIN_STRAT_COUNT = 20

def _strat_key(attack):
    counts = attack.value_counts()
    rare = counts[counts < MIN_STRAT_COUNT].index
    if len(rare) == 0:
        return attack
    key = attack.where(~attack.isin(rare), "_rare_")
    if (key == "_rare_").sum() < MIN_STRAT_COUNT:
        key = key.replace("_rare_", counts.drop(index="Benign", errors="ignore").idxmax())
    return key

def _split_stratified_robust(self, df):
    key = _strat_key(df["Attack"])
    df_train, df_val_test = train_test_split(df, test_size=0.2, random_state=self.seed, stratify=key)
    df_val, df_test = train_test_split(df_val_test, test_size=0.5, random_state=self.seed, stratify=key.loc[df_val_test.index])
    if self.TIMESTAMP_COL in df.columns:
        df_train, df_val, df_test = (d.sort_values(by=self.TIMESTAMP_COL) for d in (df_train, df_val, df_test))
    return df_train.copy(), df_val.copy(), df_test.copy()

if not getattr(NetFlowDataset, "_robust_split_patched", False):
    NetFlowDataset._split_stratified = _split_stratified_robust
    NetFlowDataset._robust_split_patched = True

def official_cache_name(protocol):
    base = DATASET if FRACTION is None else f"{DATASET}_{str(FRACTION).replace('.', '_')}"
    return base if protocol == "stratified" else f"{base}_{protocol}"

def work_dir(protocol, seed):
    w = LOCAL / RUN_TAG / f"{protocol}_seed{seed}"
    w.mkdir(parents=True, exist_ok=True)
    link = w / DATASET
    if not link.exists():
        link.symlink_to(RAW_DIR, target_is_directory=True)
    return w

def split_dir(protocol, seed):
    d = RUN_DIR / "splits" / f"{protocol}_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d

def raw_splits(seed, protocol):
    """Exactly mirrors NetFlowDataset._process up to the split (official split code is reused)."""
    df = df_full if "df_full" in globals() else pd.read_parquet(PARQUET_PATH)
    if FRACTION is not None:
        df = df.groupby(by="Attack").sample(frac=FRACTION, random_state=seed)
    x = df.drop(columns=["Attack", "Label"]).replace([np.inf, -np.inf], np.nan).fillna(0)
    df = pd.concat([x, df[["Attack", "Label"]]], axis=1)
    ds = NetFlowDataset.__new__(NetFlowDataset)
    ds.name, ds.seed, ds.split_mode, ds.distribution_segment = DATASET, seed, protocol, "pre_shift"
    ds.fraction, ds.data_type = FRACTION, "benign"
    return ds._split_dataframe(df)

def build_graph(df, scaler, clip=True):
    """Raw NetFlow rows -> graph dict, same scaling and structure as the official code."""
    X = scaler.transform(df[EDGE_FEATS])
    if clip:
        X = np.clip(X, -10, 10)
    codes, uniques = pd.factorize(pd.concat([df[SRC], df[DST]], ignore_index=True))
    n = len(df)
    return {
        "edge_index": torch.tensor(np.stack([codes[:n], codes[n:]]), dtype=torch.long),
        "edge_attr": torch.tensor(X, dtype=torch.float),
        "y": torch.tensor(df["Label"].to_numpy(), dtype=torch.long),
        "num_nodes": int(len(uniques)),
    }

def data_to_graph(d):
    return {"edge_index": d.edge_index, "edge_attr": d.edge_attr, "y": d.edge_labels, "num_nodes": int(d.num_nodes)}

def canonical_structure(ei):
    """Relabel nodes by order of first appearance, so two graphs with the same structure compare equal."""
    return pd.factorize(ei.numpy().ravel())[0].reshape(2, -1)

def load_scaler(protocol, seed):
    with open(LOCAL / RUN_TAG / f"{protocol}_seed{seed}" / "pyg_graph_data" / official_cache_name(protocol) / "scaler.pkl", "rb") as f:
        return pickle.load(f)

def prepare_split(protocol, seed):
    """Builds or restores the official cache and the raw splits. Idempotent."""
    w = work_dir(protocol, seed)
    local_cache = w / "pyg_graph_data" / official_cache_name(protocol)
    drive_cache = RUN_DIR / "cache" / f"{protocol}_seed{seed}" / official_cache_name(protocol)
    if not (local_cache / "test.pt").exists() and (drive_cache / "test.pt").exists():
        shutil.copytree(drive_cache, local_cache, dirs_exist_ok=True)       # restore after disconnect
    ds = NetFlowDataset(name=DATASET, data_dir=str(w), fraction=FRACTION, data_type="benign",
                        seed=seed, split_mode=protocol)
    if not (drive_cache / "test.pt").exists():
        shutil.copytree(local_cache, drive_cache, dirs_exist_ok=True)       # back up to Drive

    sd = split_dir(protocol, seed)
    if not (sd / "verification.json").exists():
        tr, va, te = raw_splits(seed, protocol)
        scaler = load_scaler(protocol, seed)
        for name, part in [("val", va), ("test", te)]:
            save_df(part.rename_axis("_rid").reset_index(), sd / f"{name}_raw.parquet")
        rng = np.random.default_rng(seed)
        ben = tr[tr["Label"] == 0]
        mal = tr[tr["Label"] == 1]
        save_df(ben.iloc[rng.choice(len(ben), min(200_000, len(ben)), replace=False)], sd / "donor_benign.parquet")
        save_df(mal.iloc[rng.choice(len(mal), min(200_000, len(mal)), replace=False)], sd / "donor_malicious.parquet")
        torch.save(build_graph(tr, scaler, clip=False), sd / "train_mixed_graph.pt")   # for the supervised baseline
        g_test = build_graph(te, scaler)
        ver = {
            "n_test": len(te), "official_n_test": int(ds.test_graph.edge_index.shape[1]),
            "edge_attr_max_abs_diff": float((g_test["edge_attr"] - ds.test_graph.edge_attr).abs().max()),
            "labels_equal": bool(torch.equal(g_test["y"], ds.test_graph.edge_labels)),
            "structure_equal": bool(np.array_equal(canonical_structure(g_test["edge_index"]),
                                                   canonical_structure(ds.test_graph.edge_index))),
        }
        assert ver["n_test"] == ver["official_n_test"] and ver["labels_equal"] and ver["structure_equal"] \
            and ver["edge_attr_max_abs_diff"] < 1e-5, f"Rebuilt graph differs from official graph: {ver}"
        save_json(ver, sd / "verification.json")
        del tr, va, te, ben, mal, g_test
    print(f"[{protocol} | seed {seed}] graphs ready, verification:", load_json(sd / "verification.json"))
    return ds

for protocol in PROTOCOLS:
    for seed in SEEDS:
        _ds = prepare_split(protocol, seed)
        print(f"  train(benign)={_ds.train_graph.edge_index.shape[1]:,}  val={_ds.val_graph.edge_index.shape[1]:,}  "
              f"test={_ds.test_graph.edge_index.shape[1]:,}  nodes={_ds.num_nodes:,}")
        del _ds; free_mem()
globals().pop("df_full", None); free_mem()      # later phases read the saved splits

# %% [markdown]
# ## Phase 2: GraphIDS reproduction and baselines
# ### 2.1 Train GraphIDS with the official script
# The checkpoint is written to Drive after every validation improvement, so a disconnect loses at most one epoch.
# A run counts as finished only when its result file exists; otherwise it resumes from the checkpoint.

# %%
def make_config(protocol, n_val=None, write=True):
    cfg_src = REPO_DIR / "configs" / f"{DATASET}.yaml"
    if not cfg_src.exists():          # no official config (e.g. ToN-IoT): reuse the UNSW-v3 hyper-parameters
        cfg_src = REPO_DIR / "configs" / "NF-UNSW-NB15-v3.yaml"
        print(f"No official config for {DATASET}; using NF-UNSW-NB15-v3 hyper-parameters.")
    cfg = yaml.safe_load(cfg_src.read_text())
    cfg["dataset"]["value"] = DATASET
    cfg["fraction"]["value"] = FRACTION
    if NUM_EPOCHS_OVERRIDE:
        cfg["num_epochs"]["value"] = NUM_EPOCHS_OVERRIDE
    if PATIENCE_OVERRIDE:
        cfg["patience"]["value"] = PATIENCE_OVERRIDE
    if n_val is not None:   # the official loaders drop incomplete batches: keep >= 4 validation batches on small subsets
        bs = cfg["batch_size"]["value"]
        while bs > 256 and bs * 4 > n_val:
            bs //= 2
        cfg["batch_size"]["value"] = bs
    out = RUN_DIR / "configs" / f"{DATASET}_{protocol}.yaml"
    if write:
        out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out, {k: v["value"] for k, v in cfg.items()}

def ckpt_path(protocol, seed):
    return RUN_DIR / "checkpoints" / f"GraphIDS_{protocol}_seed{seed}.ckpt"

def train_graphids(protocol, seed):
    res_path = RUN_DIR / "results" / f"graphids_official_{protocol}_seed{seed}.json"
    if res_path.exists():
        print(f"[{protocol} | seed {seed}] already trained:", load_json(res_path))
        return load_json(res_path)
    ds = prepare_split(protocol, seed)
    n_val = int(ds.val_graph.edge_index.shape[1]); del ds; free_mem()
    cfg_path = RUN_DIR / "configs" / f"{DATASET}_{protocol}.yaml"
    if not cfg_path.exists():            # keep the same config when resuming
        cfg_path, hp = make_config(protocol, n_val)
    hp = {k: v["value"] for k, v in yaml.safe_load(cfg_path.read_text()).items()}
    ckpt = ckpt_path(protocol, seed)
    if ckpt.exists():
        print("Resuming from checkpoint", ckpt)
    cmd = [sys.executable, "-u", "main.py", "--data_dir", str(work_dir(protocol, seed)), "--config", str(cfg_path),
           "--seed", str(seed), "--split_mode", protocol, "--checkpoint", str(ckpt)]
    env = dict(os.environ, WANDB_MODE="offline", WANDB_SILENT="true", PYTHONUNBUFFERED="1")
    log_path = RUN_DIR / "logs" / f"graphids_{protocol}_seed{seed}.log"
    t0 = time.time()
    out = []
    with subprocess.Popen(cmd, cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for chunk in iter(lambda: p.stdout.read(200), ""):
            print(chunk, end="", flush=True); out.append(chunk)
    text = "".join(out)
    with open(log_path, "a") as f:
        f.write(text)
    if p.returncode != 0:
        raise RuntimeError(f"Training failed (see {log_path})")
    num = lambda pat: float(re.findall(pat, text)[-1])
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    res = {"protocol": protocol, "seed": seed, "test_macro_f1": num(r"Test macro F1-score: ([\d.]+)"),
           "test_pr_auc": num(r"Test PR-AUC/AP: ([\d.]+)"), "pred_time_s": num(r"Test prediction time: ([\d.]+)"),
           "best_epoch": int(ck["epoch"]), "val_threshold": float(ck["threshold"]), "batch_size": hp["batch_size"],
           "wall_time_min": round((time.time() - t0) / 60, 1)}
    save_json(res, res_path)
    return res

for protocol in PROTOCOLS:
    for seed in SEEDS:
        print(train_graphids(protocol, seed))

# %% [markdown]
# ### 2.2 Full-graph GraphIDS scorer
# Attacks change the graph, so the trained model must re-score any graph. This scorer reuses the trained weights and runs the
# same computation as the official evaluation (node = mean of *incoming* flow features, flow embedding from its two
# endpoints, Transformer reconstruction over random windows of 512 flows) on the full graph instead of sampled mini-batches.
# The cell compares it with the official test numbers; small gaps come only from neighbour sampling and window composition.

# %%
def sage_node_emb(layer, g):
    h = layer.propagate(g["edge_index"], edge_attr=g["edge_attr"], size=(g["num_nodes"], g["num_nodes"]))
    return layer.relu(layer.fc_neigh(h))

def sage_edge_emb(layer, node_h, edge_index, ids=None):
    ei = edge_index if ids is None else edge_index[:, ids]
    return layer.dropout(layer.fc_edge(torch.cat([node_h[ei[0]], node_h[ei[1]]], dim=1)))

def to_dev(g):
    return {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in g.items()}

def metrics(scores, y, thr):
    y = np.asarray(y); pred = (scores > thr).astype(int)
    return {"macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "pr_auc": average_precision_score(y, scores) if y.any() else np.nan,
            "roc_auc": roc_auc_score(y, scores) if 0 < y.mean() < 1 else np.nan,
            "recall": pred[y == 1].mean() if y.any() else np.nan,
            "fpr": pred[y == 0].mean() if (y == 0).any() else np.nan}

def val_threshold(scores, y):
    return float(find_threshold(torch.tensor(scores), torch.tensor(y), method="validation_f1"))

class GraphIDSDetector:
    name = "GraphIDS"
    def __init__(self, ckpt, hp, edim_in):
        self.window = hp["window_size"]; self.ae_bs = hp["ae_batch_size"]
        self.model = GraphIDS(ndim_in=edim_in, edim_in=edim_in, edim_out=hp["edim_out"], embed_dim=hp["ae_embedding_dim"],
                              num_heads=4, num_layers=hp["num_layers"], window_size=hp["window_size"],
                              dropout=hp["dropout"], ae_dropout=hp["ae_dropout"], positional_encoding=hp["positional_encoding"],
                              agg_type=hp["agg_type"], mask_ratio=hp["mask_ratio"],
                              ae_feedforward_dim=hp.get("ae_feedforward_dim", 256)).to(DEVICE)
        self.model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True)["model_state_dict"])
        self.model.eval()
        self.threshold = None

    @torch.no_grad()
    def score(self, g, seed=0):
        g = to_dev(g); enc, ae = self.model.encoder, self.model.transformer
        node_h = sage_node_emb(enc, g)
        E = g["edge_index"].shape[1]
        perm = torch.randperm(E, generator=torch.Generator().manual_seed(seed)).to(DEVICE)
        scores = torch.empty(E, device=DEVICE)
        chunk = self.window * self.ae_bs
        for s in range(0, E, chunk):
            ids = perm[s:s + chunk]
            emb = sage_edge_emb(enc, node_h, g["edge_index"], ids)
            n_full = (len(ids) // self.window) * self.window
            parts = []
            if n_full:
                x = emb[:n_full].view(-1, self.window, emb.shape[1])
                parts.append(((ae(x) - x) ** 2).mean(-1).reshape(-1))
            if n_full < len(ids):
                x = emb[n_full:].unsqueeze(0)
                parts.append(((ae(x) - x) ** 2).mean(-1).reshape(-1))
            scores[ids] = torch.cat(parts)
        return scores.cpu().numpy()

def load_hp(protocol):
    cfg_path = RUN_DIR / "configs" / f"{DATASET}_{protocol}.yaml"
    return {k: v["value"] for k, v in yaml.safe_load(cfg_path.read_text()).items()}

def get_graphids(protocol, seed, val_g=None):
    edim_in = len(EDGE_FEATS)
    det = GraphIDSDetector(ckpt_path(protocol, seed), load_hp(protocol), edim_in)
    thr_path = RUN_DIR / "results" / f"graphids_fullgraph_threshold_{protocol}_seed{seed}.json"
    if thr_path.exists():
        det.threshold = load_json(thr_path)["threshold"]
    else:
        vs = det.score(val_g, seed=0)
        det.threshold = val_threshold(vs, val_g["y"].numpy())
        save_json({"threshold": det.threshold}, thr_path)
    return det

def load_eval_graphs(protocol, seed):
    sd = split_dir(protocol, seed); scaler = load_scaler(protocol, seed)
    val_raw = pd.read_parquet(sd / "val_raw.parquet"); test_raw = pd.read_parquet(sd / "test_raw.parquet")
    return val_raw, test_raw, build_graph(val_raw, scaler), build_graph(test_raw, scaler), scaler

check_rows = []
for protocol in PROTOCOLS:
    for seed in SEEDS:
        prepare_split(protocol, seed)
        _, _, val_g, test_g, _ = load_eval_graphs(protocol, seed)
        det = get_graphids(protocol, seed, val_g)
        m = metrics(det.score(test_g, seed=0), test_g["y"].numpy(), det.threshold)
        off = load_json(RUN_DIR / "results" / f"graphids_official_{protocol}_seed{seed}.json")
        check_rows.append({"protocol": protocol, "seed": seed, "official_f1": off["test_macro_f1"], "fullgraph_f1": m["macro_f1"],
                           "official_pr_auc": off["test_pr_auc"], "fullgraph_pr_auc": m["pr_auc"]})
        del det, val_g, test_g; free_mem()
check_df = pd.DataFrame(check_rows).round(4)
save_df(check_df, RUN_DIR / "tables" / "graphids_scorer_check.csv")
print(check_df.to_string(index=False))

# %% [markdown]
# ### 2.3 Baselines
# All baselines use the same splits, the same feature scaling and a validation threshold chosen by macro-F1 (as GraphIDS does).
# * **IsolationForest** (per-flow, unsupervised, benign training flows)
# * **Feature autoencoder** (per-flow MLP, self-supervised on benign flows)
# * **E-GraphSAGE** (supervised, one layer, same edge encoder as GraphIDS, trained with labels)
# * **Anomal-E-style** (re-implementation: E-GraphSAGE encoder trained with edge-level Deep Graph Infomax on benign flows, then IsolationForest on the embeddings)

# %%
class IFDetector:
    name = "IsolationForest"
    def fit(self, train_g, seed):
        X = train_g["edge_attr"].numpy(); rng = np.random.default_rng(seed)
        X = X[rng.choice(len(X), min(200_000, len(X)), replace=False)]
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X)
        return self
    def score(self, g, seed=0):
        return -self.m.score_samples(g["edge_attr"].numpy())

class FeatureAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d))
    def forward(self, x):
        return self.net(x)

class AEDetector:
    name = "FeatureAE"
    def fit(self, train_g, seed, epochs=10):
        set_seed(seed); X = train_g["edge_attr"]
        self.m = FeatureAE(X.shape[1]).to(DEVICE); opt = torch.optim.Adam(self.m.parameters(), 1e-3)
        for _ in range(epochs):
            for ids in torch.randperm(len(X)).split(4096):
                xb = X[ids].to(DEVICE); loss = F.mse_loss(self.m(xb), xb)
                opt.zero_grad(); loss.backward(); opt.step()
        self.m.eval(); return self
    @torch.no_grad()
    def score(self, g, seed=0):
        out = []
        for xb in g["edge_attr"].split(200_000):
            xb = xb.to(DEVICE); out.append(((self.m(xb) - xb) ** 2).mean(1).cpu())
        return torch.cat(out).numpy()

class EGraphSAGESup(nn.Module):
    def __init__(self, d, dim=96):
        super().__init__()
        self.enc = SAGELayer(d, d, dim, "mean", 0.2); self.head = nn.Linear(dim, 2)
    def forward(self, g, ids=None):
        return self.head(sage_edge_emb(self.enc, sage_node_emb(self.enc, g), g["edge_index"], ids))

class EGSDetector:
    name = "E-GraphSAGE (sup.)"
    def fit(self, train_g, seed, steps=300, bs=65_536):
        set_seed(seed); g = to_dev(train_g); y = g["y"]
        self.m = EGraphSAGESup(g["edge_attr"].shape[1]).to(DEVICE); opt = torch.optim.Adam(self.m.parameters(), 1e-3)
        w = torch.tensor([1.0, float((y == 0).sum() / max(1, (y == 1).sum()))], device=DEVICE).clamp(max=50)
        self.m.train()
        for _ in range(steps):
            ids = torch.randint(0, len(y), (min(bs, len(y)),), device=DEVICE)
            loss = F.cross_entropy(self.m(g, ids), y[ids], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        self.m.eval(); return self
    @torch.no_grad()
    def score(self, g, seed=0):
        return torch.softmax(self.m(to_dev(g)), 1)[:, 1].cpu().numpy()

class AnomalEDetector:
    name = "Anomal-E-style"
    def fit(self, train_g, seed, steps=200, bs=65_536):
        set_seed(seed); g = to_dev(train_g); d = g["edge_attr"].shape[1]; E = g["edge_index"].shape[1]
        self.enc = SAGELayer(d, d, 96, "mean", 0.0).to(DEVICE); disc = nn.Bilinear(96, 96, 1).to(DEVICE)
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(disc.parameters()), 1e-3)
        for _ in range(steps):
            g_neg = dict(g, edge_attr=g["edge_attr"][torch.randperm(E, device=DEVICE)])   # corruption: shuffled flow features
            ids = torch.randint(0, E, (min(bs, E),), device=DEVICE)
            pos = sage_edge_emb(self.enc, sage_node_emb(self.enc, g), g["edge_index"], ids)
            neg = sage_edge_emb(self.enc, sage_node_emb(self.enc, g_neg), g["edge_index"], ids)
            summ = torch.sigmoid(pos.mean(0, keepdim=True)).expand_as(pos)
            lp, ln = disc(pos, summ), disc(neg, summ)
            loss = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            opt.zero_grad(); loss.backward(); opt.step()
        self.enc.eval()
        emb = self.embed(train_g); rng = np.random.default_rng(seed)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(emb[rng.choice(len(emb), min(200_000, len(emb)), replace=False)])
        return self
    @torch.no_grad()
    def embed(self, g):
        g = to_dev(g); return sage_edge_emb(self.enc, sage_node_emb(self.enc, g), g["edge_index"]).cpu().numpy()
    def score(self, g, seed=0):
        return -self.iforest.score_samples(self.embed(g))

BASELINES = {"IsolationForest": IFDetector, "FeatureAE": AEDetector, "E-GraphSAGE (sup.)": EGSDetector, "Anomal-E-style": AnomalEDetector}

def get_baseline(name, protocol, seed, val_g=None):
    path = RUN_DIR / "models" / f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')}_{protocol}_seed{seed}.joblib"
    if path.exists():
        det = joblib.load(path)
    else:
        sd = split_dir(protocol, seed)
        if name == "E-GraphSAGE (sup.)":
            train_g = torch.load(sd / "train_mixed_graph.pt", weights_only=False)
        else:
            ds = NetFlowDataset(name=DATASET, data_dir=str(work_dir(protocol, seed)), fraction=FRACTION, data_type="benign", seed=seed, split_mode=protocol)
            train_g = data_to_graph(ds.train_graph); del ds
        t0 = time.time()
        det = BASELINES[name]().fit(train_g, seed)
        det.train_time_s = time.time() - t0
        det.threshold = val_threshold(det.score(val_g), val_g["y"].numpy())
        for attr in ["m", "enc"]:          # store torch modules on CPU
            if hasattr(det, attr) and isinstance(getattr(det, attr), nn.Module):
                getattr(det, attr).cpu()
        joblib.dump(det, path)
        del train_g; free_mem()
    for attr in ["m", "enc"]:
        if hasattr(det, attr) and isinstance(getattr(det, attr), nn.Module):
            getattr(det, attr).to(DEVICE).eval()
    return det

# %% [markdown]
# ### 2.4 Clean performance table

# %%
clean_path = RUN_DIR / "results" / "clean_results.csv"
rows = []
for protocol in PROTOCOLS:
    for seed in SEEDS:
        prepare_split(protocol, seed)
        _, _, val_g, test_g, _ = load_eval_graphs(protocol, seed)
        y = test_g["y"].numpy()
        dets = [get_graphids(protocol, seed, val_g)] + [get_baseline(n, protocol, seed, val_g) for n in BASELINES]
        for det in dets:
            t0 = time.time(); s = det.score(test_g, seed=0); dt = time.time() - t0
            rows.append({"protocol": protocol, "seed": seed, "detector": det.name, **metrics(s, y, det.threshold),
                         "inference_s": dt, "train_s": getattr(det, "train_time_s", np.nan)})
            print(f"[{protocol} | seed {seed}] {det.name:20s} F1={rows[-1]['macro_f1']:.4f}  PR-AUC={rows[-1]['pr_auc']:.4f}")
        del dets, val_g, test_g; free_mem()
clean = pd.DataFrame(rows)
save_df(clean, clean_path)
summary = clean.groupby(["protocol", "detector"])[["macro_f1", "pr_auc", "roc_auc", "recall", "fpr"]].agg(["mean", "std"]).round(4)
save_df(summary.reset_index(), RUN_DIR / "tables" / "table_clean_performance.csv")
summary

# %% [markdown]
# ## Phase 3: Threat model
#
# **Setting.** A trained, frozen GraphIDS monitors a network. Flows are collected over a monitoring window and turned into a
# host graph; each flow is scored by its reconstruction error and flagged when the error exceeds the validation threshold.
#
# **Attacker goal (evasion).** Keep the malicious flows already being sent (targets) below the threshold, without stopping the attack.
#
# **Capability.** The attacker controls only its own hosts: the hosts that originate malicious traffic (set *A*), plus optionally
# brand-new hosts it brings online (AddNode). It can **add** flows that start at these hosts and can **pad or delay** its own
# malicious flows. It cannot delete, alter or reorder anyone else's traffic, and cannot touch the collector or the model.
#
# **Plausibility constraints.** Every injected flow is a copy of a real benign (or the attacker's own malicious) NetFlow record
# with new endpoints, a fresh ephemeral source port and a timestamp next to its target, so every feature value is one that real
# traffic produced. Feature padding only increases bytes and durations within bounds and updates dependent rate features.
#
# **Budget.** *k* = injected flows per target flow (or relative padding size for the feature attack).
#
# **Knowledge.** Phase 4 baselines are knowledge-free (random). The new attack in Phase 5 will consider white-box and black-box (surrogate) settings.
#
# **Architectural observation.** In GraphIDS a host's embedding is the mean of the features of its **incoming** flows, and a flow's
# embedding is built from its source and destination embeddings. So injected flows only affect a target flow *u → v* when they
# enter *u* or *v*. The cell below measures, for the selected targets, how many incoming flows *u* and *v* already have (a
# low in-degree means a small budget can shift the mean), which motivates the targeted attack in Phase 5.

# %%
sd = split_dir(ATTACK_PROTOCOL, ATTACK_SEED)
val_raw, test_raw, val_g, test_g, SCALER = load_eval_graphs(ATTACK_PROTOCOL, ATTACK_SEED)
GRAPHIDS = get_graphids(ATTACK_PROTOCOL, ATTACK_SEED, val_g)
DETECTORS = [GRAPHIDS] + [get_baseline(n, ATTACK_PROTOCOL, ATTACK_SEED, val_g) for n in BASELINES]
DONOR_BEN = pd.read_parquet(sd / "donor_benign.parquet")
DONOR_MAL = pd.read_parquet(sd / "donor_malicious.parquet")
ATTACKER_HOSTS = sorted(test_raw.loc[test_raw["Label"] == 1, SRC].unique())
print(f"Attacker-controlled hosts in test split: {len(ATTACKER_HOSTS)}")

# Targets: malicious test flows that GraphIDS detects on the clean graph (fixed for every attack and detector)
targets_path = RUN_DIR / "results" / f"targets_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.json"
if targets_path.exists():
    TARGETS = np.array(load_json(targets_path)["row_positions"])
else:
    clean_scores = GRAPHIDS.score(test_g, seed=0)
    det_mal = test_raw.index[(test_raw["Label"] == 1).to_numpy() & (clean_scores > GRAPHIDS.threshold)]
    pool = test_raw.loc[det_mal]
    rng = np.random.default_rng(ATTACK_SEED)
    share = pool["Attack"].value_counts(normalize=True)
    picks = []
    for c, frac in share.items():               # stratified by attack class, at least one per class
        idx = pool.index[pool["Attack"] == c].to_numpy()
        n = min(len(idx), max(1, int(round(frac * N_TARGETS))))
        picks.extend(rng.choice(idx, n, replace=False))
    TARGETS = np.array(sorted(picks))
    save_json({"row_positions": TARGETS.tolist(), "n_detected_malicious": int(len(det_mal)),
               "n_malicious": int(test_raw["Label"].sum())}, targets_path)
print(f"Targets: {len(TARGETS)} detected malicious flows")

# Endpoint in-degree analysis
indeg = test_raw[DST].value_counts()
tg = test_raw.iloc[TARGETS]
endp = pd.DataFrame({"Attack": tg["Attack"].values,
                     "src_in_degree": tg[SRC].map(indeg).fillna(0).astype(int).values,
                     "dst_in_degree": tg[DST].map(indeg).fillna(0).astype(int).values})
tab = endp.groupby("Attack")[["src_in_degree", "dst_in_degree"]].median().astype(int)
tab["targets"] = endp["Attack"].value_counts()
save_df(tab.reset_index(), RUN_DIR / "tables" / "threat_model_endpoint_indegree.csv")
print("Median incoming flows at the target endpoints (low = easier to shift):"); print(tab)

fig, ax = plt.subplots(figsize=(6, 3.3))
bins = np.logspace(0, np.log10(max(2, endp[["src_in_degree", "dst_in_degree"]].max().max() + 1)), 30)
ax.hist(endp["src_in_degree"] + 1, bins=bins, alpha=.7, label="source host u (attacker)")
ax.hist(endp["dst_in_degree"] + 1, bins=bins, alpha=.7, label="destination host v (victim)")
ax.set_xscale("log"); ax.set_xlabel("Incoming flows at endpoint + 1 (log)"); ax.set_ylabel("Target flows")
ax.legend(); ax.set_title("How much traffic already shapes each target's endpoints")
savefig(fig, "fig_threat_model_endpoint_indegree"); plt.show()

# %% [markdown]
# ### 3.1 Problem-space flow generator and constraint checker
# Every attack in Phase 4 (and later Phase 5) builds raw NetFlow rows with these helpers and must pass `check_constraints`.

# %%
EPHEMERAL = (49152, 65535)
NEW_NODE_PREFIX = "10.250."
_donors_all = pd.concat([DONOR_BEN[EDGE_FEATS], DONOR_MAL[EDGE_FEATS]])
FEAT_MIN, FEAT_MAX = _donors_all.min(), _donors_all.max()   # value range seen in real training traffic
del _donors_all

def make_flows(donors, src_ips, dst_ips, t_ref, rng):
    """Copy real NetFlow records and give them new endpoints, a fresh source port and a timestamp next to t_ref."""
    f = donors.copy()
    f[SRC] = np.asarray(src_ips); f[DST] = np.asarray(dst_ips)
    if "L4_SRC_PORT" in f:
        f["L4_SRC_PORT"] = rng.integers(*EPHEMERAL, len(f))
    if IS_V3:
        dur = (f[TS_END] - f[TS_START]).clip(lower=0).to_numpy()
        start = np.asarray(t_ref) + rng.integers(-5000, 5000, len(f))
        f[TS_START] = start; f[TS_END] = start + dur
    f["Attack"] = "Injected"; f["Label"] = 1
    return f

def assemble(test_raw, injected):
    base = test_raw.assign(_injected=False, _orig=np.arange(len(test_raw)))
    if injected is None or len(injected) == 0:
        return base
    inj = injected.assign(_injected=True, _orig=-1).reindex(columns=base.columns)
    inj["_rid"] = -1
    out = pd.concat([base, inj], ignore_index=True)
    return out.sort_values(TS_START, kind="stable").reset_index(drop=True) if IS_V3 else out

def check_constraints(pert, test_raw, allowed_sources, modified_rows=None, mod_cols=None):
    orig = pert[~pert["_injected"]].sort_values("_orig")
    assert len(orig) == len(test_raw), "original flows were deleted"
    cols = [c for c in test_raw.columns if c != "_rid"]
    a = orig[cols].reset_index(drop=True); b = test_raw[cols].reset_index(drop=True)
    unchanged = (a == b) | (a.isna() & b.isna())
    if modified_rows is not None:      # feature attack: only target rows and allowed columns may change
        unchanged.loc[modified_rows, mod_cols] = True
    assert unchanged.all().all(), "an original flow was altered outside the allowed rows/columns"
    inj = pert[pert["_injected"]]
    if len(inj):
        assert inj[SRC].isin(allowed_sources).all(), "injected flow starts outside the attacker's hosts"
        X = inj[EDGE_FEATS].drop(columns=["L4_SRC_PORT"], errors="ignore")
        assert ((X >= FEAT_MIN[X.columns]) & (X <= FEAT_MAX[X.columns])).all().all(), "injected flow has implausible feature values"
    return {"injected": int(pert["_injected"].sum()), "constraints": "ok"}

# quick self-test of the generator
_rng = np.random.default_rng(0)
_t = test_raw.iloc[TARGETS[:3]]
_f = make_flows(DONOR_BEN.sample(3, random_state=0), _t[SRC].values, _t[DST].values,
                _t[TS_START].values if IS_V3 else np.zeros(3), _rng)
print(check_constraints(assemble(test_raw, _f), test_raw, set(ATTACKER_HOSTS)))

# %% [markdown]
# ## Phase 4: Baseline attacks
# | Attack | Source of idea | What the attacker adds |
# |---|---|---|
# | **RandInj-LD** | Galli et al. 2026 (structural adversarial examples) | *k* benign-looking flows per target from attacker hosts to random **low-degree** hosts |
# | **C2x-B** | Venturi et al. (problem-space structural attack) | *k* benign-looking flows per target from the target's own source host to random hosts |
# | **C2x-M** | Venturi et al. | same, but replaying the attacker's own malicious flow records |
# | **AddNode** | Venturi et al. | one new attacker host per target sending *k* benign-looking flows, split between *u* and *v* |
# | **FeatPad** | classic feature-space evasion, kept realistic | pads bytes and delays timing of the target flow itself by up to *k*·10 % (no new flows) |
# | **NoAttack** | control | nothing; measures how many targets flip only because the random windows change |
#
# Metrics per run: **ASR** (share of targets that drop below the threshold), recall on all original malicious flows,
# macro-F1 on original flows, false-positive rate on original benign flows (collateral), and **injected-flag rate**
# (share of injected flows the detector flags, i.e. how visible the attack is; lower is stealthier).

# %%
def _pick_donors(pool, n, rng):
    return pool.iloc[rng.integers(0, len(pool), n)].reset_index(drop=True)

def _t_ref(tg, reps):
    return np.repeat(tg[TS_START].to_numpy(), reps) if IS_V3 else np.zeros(len(tg) * reps)

def atk_none(test_raw, targets, k, rng):
    return assemble(test_raw, None), {}

def atk_randinj_ld(test_raw, targets, k, rng):
    tg = test_raw.iloc[targets]; n = len(tg) * k
    deg = test_raw[DST].value_counts().reindex(pd.unique(pd.concat([test_raw[SRC], test_raw[DST]])), fill_value=0)
    low = deg[deg <= deg.median()].index.to_numpy()
    f = make_flows(_pick_donors(DONOR_BEN, n, rng), rng.choice(ATTACKER_HOSTS, n), rng.choice(low, n), _t_ref(tg, k), rng)
    return assemble(test_raw, f), {"allowed": set(ATTACKER_HOSTS)}

def atk_c2x(test_raw, targets, k, rng, malicious=False):
    tg = test_raw.iloc[targets]; n = len(tg) * k
    hosts = pd.unique(pd.concat([test_raw[SRC], test_raw[DST]]))
    pool = DONOR_MAL if (malicious and len(DONOR_MAL)) else DONOR_BEN
    f = make_flows(_pick_donors(pool, n, rng), np.repeat(tg[SRC].to_numpy(), k), rng.choice(hosts, n), _t_ref(tg, k), rng)
    return assemble(test_raw, f), {"allowed": set(ATTACKER_HOSTS)}

def atk_addnode(test_raw, targets, k, rng):
    tg = test_raw.iloc[targets].reset_index(drop=True)
    new_ips = np.array([f"{NEW_NODE_PREFIX}{i // 250}.{i % 250 + 1}" for i in range(len(tg))])
    src = np.repeat(new_ips, k)
    to_src = np.tile(np.arange(k) < (k + 1) // 2, len(tg))        # half to u, half to v
    dst = np.where(to_src, np.repeat(tg[SRC].to_numpy(), k), np.repeat(tg[DST].to_numpy(), k))
    f = make_flows(_pick_donors(DONOR_BEN, len(src), rng), src, dst, _t_ref(tg, k), rng)
    return assemble(test_raw, f), {"allowed": set(ATTACKER_HOSTS) | set(new_ips)}

PAD_COLS = [c for c in ["IN_BYTES", "OUT_BYTES", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"] if c in EDGE_FEATS]
TIME_COLS = [c for c in ["FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
                         "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX",
                         "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV"] if c in EDGE_FEATS]
RATE_COLS = [c for c in ["SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT"] if c in EDGE_FEATS]

def atk_featpad(test_raw, targets, k, rng):
    eps = 0.1 * k                                              # k=1 -> +10 %, k=10 -> +100 %
    pert = test_raw.copy()
    rows = pert.index[targets]
    pad = 1 + rng.uniform(0, eps, len(rows)); delay = 1 + rng.uniform(0, eps, len(rows))
    def _set(c, factor):
        pert.loc[rows, c] = np.round(pert.loc[rows, c].to_numpy() * factor).astype(pert[c].dtype)
    for c in PAD_COLS:
        _set(c, pad)
    for c in TIME_COLS:
        _set(c, delay)
    for c in RATE_COLS:                                        # throughput = bytes / time
        _set(c, pad / delay)
    if IS_V3:
        dur = (pert.loc[rows, TS_END] - pert.loc[rows, TS_START]).to_numpy()
        pert.loc[rows, TS_END] = (pert.loc[rows, TS_START].to_numpy() + np.round(dur * delay)).astype(pert[TS_END].dtype)
    out = assemble(pert, None)
    return out, {"allowed": set(ATTACKER_HOSTS), "modified_rows": rows, "mod_cols": PAD_COLS + TIME_COLS + RATE_COLS + ([TS_END] if IS_V3 else [])}

ATTACKS = {"NoAttack": atk_none, "RandInj-LD": atk_randinj_ld, "C2x-B": atk_c2x,
           "C2x-M": lambda t, tg, k, r: atk_c2x(t, tg, k, r, malicious=True), "AddNode": atk_addnode, "FeatPad": atk_featpad}

# %%
res_path = RUN_DIR / "results" / f"attack_results_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.csv"
done = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame(columns=["attack", "k", "rep", "detector"])
done_keys = set(zip(done["attack"], done["k"].astype(int), done["rep"].astype(int), done["detector"]))
results = done.to_dict("records")
clean_cache = {}
y_orig = test_raw["Label"].to_numpy()

grid = [("NoAttack", 0, r) for r in range(max(N_REPS, 3))] + [(a, k, r) for a in ATTACKS if a != "NoAttack" for k in K_LIST for r in range(N_REPS)]
t_start = time.time()
for i, (atk, k, rep) in enumerate(grid):
    todo = [d for d in DETECTORS if (atk, k, rep, d.name) not in done_keys]
    if not todo:
        continue
    rng = np.random.default_rng(10_000 * rep + k)
    pert, info = ATTACKS[atk](test_raw, TARGETS, k, rng)
    if atk == "FeatPad":
        check_constraints(pert, test_raw, info["allowed"], info["modified_rows"], info["mod_cols"])
    elif atk != "NoAttack":
        check_constraints(pert, test_raw, info["allowed"])
    g = build_graph(pert, SCALER)
    inj = pert["_injected"].to_numpy(); orig_pos = pert["_orig"].to_numpy()
    order = np.argsort(np.where(inj, np.iinfo(np.int64).max, orig_pos), kind="stable")[: (~inj).sum()]   # original rows in original order
    for det in todo:
        s = det.score(g, seed=rep + 1)
        s_orig = s[order]
        m = metrics(s_orig, y_orig, det.threshold)
        if det.name not in clean_cache:
            clean_cache[det.name] = det.score(test_g, seed=0)
        clean_t = clean_cache[det.name][TARGETS]
        detected_before = clean_t > det.threshold
        after = s_orig[TARGETS] > det.threshold
        results.append({"attack": atk, "k": k, "rep": rep, "detector": det.name,
                        "asr": float((~after[detected_before]).mean()) if detected_before.any() else np.nan,
                        "targets_detected_clean": int(detected_before.sum()),
                        "median_score_ratio": float(np.median(s_orig[TARGETS] / np.maximum(clean_t, 1e-12))),
                        "recall_all": m["recall"], "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"], "fpr_collateral": m["fpr"],
                        "injected": int(inj.sum()), "injected_flag_rate": float((s[inj] > det.threshold).mean()) if inj.any() else np.nan})
    save_df(pd.DataFrame(results), res_path)          # checkpoint after every configuration
    print(f"[{i+1}/{len(grid)}] {atk:10s} k={k:<3d} rep={rep}  GraphIDS ASR="
          f"{[r['asr'] for r in results if r['attack']==atk and r['k']==k and r['rep']==rep and r['detector']=='GraphIDS'][-1]:.3f}"
          f"  ({(time.time()-t_start)/60:.1f} min)")
    del pert, g; free_mem()
att = pd.DataFrame(results)
print("Attack grid complete:", len(att), "rows")

# %% [markdown]
# ### 4.1 Results: tables and figures

# %%
att = pd.read_csv(res_path)
noise = att[att["attack"] == "NoAttack"].groupby("detector")["asr"].mean()
tab = (att[att["attack"] != "NoAttack"].groupby(["detector", "attack", "k"])[["asr", "injected_flag_rate", "recall_all", "fpr_collateral"]]
       .agg(["mean", "std"]).round(4))
save_df(tab.reset_index(), RUN_DIR / "tables" / "table_attack_results_full.csv")
kmax = max(K_LIST)
top = att[(att["k"] == kmax) & (att["attack"] != "NoAttack")].pivot_table(index="detector", columns="attack", values="asr", aggfunc="mean").round(3)
top["noise floor (NoAttack)"] = noise.round(3)
save_df(top.reset_index(), RUN_DIR / "tables" / "table_asr_at_max_budget.csv")
print(f"Attack success rate at the largest budget (k={kmax}):"); print(top.to_string())

dets = [d.name for d in DETECTORS]; atks = [a for a in ATTACKS if a != "NoAttack"]
colors = dict(zip(atks, ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]))
fig, axes = plt.subplots(1, len(dets), figsize=(3.1 * len(dets), 3.2), sharey=True)
for ax, dname in zip(np.atleast_1d(axes), dets):
    for a in atks:
        sub = att[(att["detector"] == dname) & (att["attack"] == a)].groupby("k")["asr"].agg(["mean", "std"]).dropna(subset=["mean"])
        if sub.empty:      # this detector missed every target on clean data, so ASR is undefined
            continue
        ax.errorbar(sub.index, sub["mean"], yerr=sub["std"].fillna(0), marker="o", ms=3, capsize=2, label=a, color=colors[a])
    if not ax.lines:
        ax.text(0.5, 0.5, "missed all targets\non clean data", ha="center", va="center", transform=ax.transAxes, color="grey", fontsize=8)
    ax.axhline(noise.get(dname, 0), ls="--", c="grey", lw=1)
    ax.set_xscale("log"); ax.set_xlim(0.7, max(K_LIST) * 1.4); ax.set_ylim(-0.03, 1.03)
    ax.set_title(dname, fontsize=9); ax.set_xlabel("budget k")
np.atleast_1d(axes)[0].set_ylabel("Attack success rate")
_h = {l: h for ax in np.atleast_1d(axes) for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(list(_h.values()), list(_h.keys()), loc="lower center", ncol=len(_h), fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("Baseline attacks: evasion vs budget (dashed = noise floor)")
fig.tight_layout(); savefig(fig, "fig_baseline_attacks_asr_vs_budget"); plt.show()

g_ = att[(att["detector"] == "GraphIDS") & (att["attack"].isin([a for a in atks if a != "FeatPad"]))].groupby(["attack", "k"])[["asr", "injected_flag_rate"]].mean().reset_index()
fig, ax = plt.subplots(figsize=(5, 3.4))
for a, sub in g_.groupby("attack"):
    ax.plot(sub["injected_flag_rate"], sub["asr"], marker="o", label=a, color=colors[a])
ax.set_xlabel("Injected flows flagged by GraphIDS (visibility)"); ax.set_ylabel("Attack success rate")
ax.set_title("GraphIDS: evasion vs visibility of injected flows"); ax.legend(fontsize=8, frameon=False)
savefig(fig, "fig_graphids_asr_vs_visibility"); plt.show()

# %% [markdown]
# ### 4.2 Summary for the paper
# The printout below summarises what Phase 4 shows; it is the motivation for the reconstruction-aware camouflage attack (Phase 5).

# %%
gi = att[att["detector"] == "GraphIDS"]
best = gi[gi["attack"] != "NoAttack"].groupby("attack")["asr"].max().sort_values(ascending=False)
print(f"GraphIDS noise floor (targets flipping with no attack): {noise.get('GraphIDS', np.nan):.3f}")
print("Best ASR per baseline attack on GraphIDS:"); print(best.round(3).to_string())
vis = gi[gi["attack"].isin(["RandInj-LD", "C2x-B", "C2x-M", "AddNode"])].groupby("attack")["injected_flag_rate"].mean()
print("Mean share of injected flows that GraphIDS flags:"); print(vis.round(3).to_string())
summary_out = {"noise_floor": noise.to_dict(), "best_asr_graphids": best.to_dict(), "injected_flag_rate_graphids": vis.to_dict(),
               "asr_at_max_budget": top.to_dict()}
save_json(summary_out, RUN_DIR / "results" / "phase4_summary.json")
print("\nAll outputs are in:", RUN_DIR)

# %% [markdown]
# ## Phase 5: ReCamo, a reconstruction-aware camouflage attack
#
# **Already on Drive?** If Phases 1 to 4 finished, *Run all* simply reloads everything (no retraining, no repeated attack grid)
# and continues here. Phase 5 results go to `results/phase5_*`, `attacks/`, `figures/fig5_*` and `tables/table5_*`.
#
# ### 5.0 Key structural property: GraphIDS scores host pairs, not individual flows
# In GraphIDS a host embedding is the mean of the features of its **incoming** flows, and a flow embedding is built only from
# its two endpoint embeddings. A flow's own features enter only through the mean at its destination. Consequently all flows
# between the same two hosts receive (almost) the same score; only the random window context of the Transformer differs.
# The cell measures this on the test set. It explains why feature padding (FeatPad) failed in Phase 4 and why an evasion
# attack must reshape **host statistics** instead of individual flows.

# %%
import math
from scipy.stats import spearmanr
from utils.trainers import train as official_train

P5 = {"budgets": [50, 100, 250, 500, 1000, 2500, 5000, 12500, 25000],   # total injected flows
      "n_cand": 512,            # real benign NetFlow records the attacker may replay
      "steps": 300, "lr": 0.1, "rounds": 2,
      "margin": 0.3,            # aim 30 % below the threshold (robust to window noise and rounding)
      "n_rep": 4, "chunk": 128, # windows per objective chunk (expectation over random window composition)
      "lambda_inj": 1.0, "lambda_col": 1.0,
      "ablation_budgets": [500, 2500],
      "sur_frac": 0.3, "sur_epochs": 40, "sur_patience": 8, "n_surrogates": 2}
if SMOKE_TEST:
    P5.update(budgets=[50, 500], n_cand=128, steps=60, ablation_budgets=[500], sur_frac=0.5, sur_epochs=3, sur_patience=3, n_surrogates=2)

s0 = GRAPHIDS.score(test_g, seed=0)
pair_key = test_raw[SRC].astype(str) + " -> " + test_raw[DST].astype(str)
logs = np.log(np.maximum(s0, 1e-12))
dfp = pd.DataFrame({"pair": pair_key.values, "log_s": logs, "y": test_raw["Label"].to_numpy()})
pair_mean = dfp.groupby("pair")["log_s"].transform("mean")
eta2 = float(((pair_mean - logs.mean()) ** 2).sum() / ((logs - logs.mean()) ** 2).sum())
ptab = dfp.groupby("pair").agg(flows=("y", "size"), malicious_share=("y", "mean"),
                               mean_log_score=("log_s", "mean"), std_log_score=("log_s", "std")).reset_index()
mixed = ptab[(ptab["malicious_share"] > 0) & (ptab["malicious_share"] < 1)]
pair_insight = {
    "unique_host_pairs": int(len(ptab)), "test_flows": int(len(dfp)),
    "variance_of_log_score_explained_by_host_pair": round(eta2, 4),
    "median_within_pair_std_log_score": float(ptab["std_log_score"].median()),
    "pairs_with_both_benign_and_malicious_flows": int(len(mixed)),
    "malicious_flows_in_mixed_pairs": int((mixed["flows"] * mixed["malicious_share"]).round().sum()),
}
save_json(pair_insight, RUN_DIR / "results" / "phase5_pair_level_insight.json")
save_df(ptab.sort_values("flows", ascending=False), RUN_DIR / "tables" / "table5_host_pair_scores.csv")
print(json.dumps(pair_insight, indent=2))

fig, ax = plt.subplots(figsize=(6.4, 3.6))
sc_ = ax.scatter(ptab["flows"], np.exp(ptab["mean_log_score"]), c=ptab["malicious_share"], cmap="coolwarm", vmin=0, vmax=1,
                 s=18, edgecolor="k", linewidth=0.3)
ax.axhline(GRAPHIDS.threshold, ls="--", c="grey", lw=1, label="detection threshold")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Flows between the host pair (log)")
ax.set_ylabel("Mean reconstruction error (log)"); ax.legend(frameon=False, fontsize=8)
plt.colorbar(sc_, ax=ax, label="share of malicious flows")
ax.set_title("GraphIDS scores are host-pair level")
savefig(fig, "fig5_pair_level_scores"); plt.show()

# %% [markdown]
# ### 5.1 Attack formulation
# Let $S_w$ and $n_w$ be the sum and count of incoming flow features at host $w$, so GraphIDS uses
# $h_w=\mathrm{ReLU}(W_n S_w/n_w)$, scores flow $u\to v$ by the reconstruction error $r(u,v)$ of $W_e[h_u\Vert h_v]$, and
# flags it when $r>\tau$. The attacker injects $c_{wj}\ge 0$ copies of real benign record $d_j$ into each controlled endpoint $w$
# (the attacker's own hosts and the victims of its target flows), sent from one of its hosts, with $\sum c_{wj}\le B$:
#
# $$\min_{c}\;\underbrace{\textstyle\sum_{(u,v)\in T}\omega_{uv}\,[\log r(u,v)-\log\tau']_+}_{\text{hide targets}}
# +\lambda_1\underbrace{\textstyle\sum_w \tfrac{c_w}{B}\,[\min_{s}\log r(s,w)-\log\tau']_+}_{\text{injected flows stay unflagged}}
# +\lambda_2\underbrace{\textstyle\sum_{(a,b)\in C}\omega_{ab}[\log r(a,b)-\log\tau']_+}_{\text{no new false alarms}}$$
#
# with $S'_w=S_w+\sum_j c_{wj}d_j$, $n'_w=n_w+\sum_j c_{wj}$ and $\tau'=(1-\text{margin})\tau$. Reconstruction errors are averaged over
# random 512-flow windows of real traffic (expectation over the window composition, since GraphIDS has no positional
# encoding). $c=B\cdot\mathrm{softmax}(\theta)$ with one extra "unused" slot, optimised with Adam, rounded by largest remainder,
# then re-optimised once with higher weight on targets still detected. Each injected flow is sent from the attacker host
# (or a fresh host) that minimises its own score. Everything is realised as raw NetFlow rows and re-scored exactly.
#
# **Knowledge settings.** **WB** (white-box): true model, threshold and the current traffic statistics. **GB** (gray-box): true
# model, but host statistics only estimated from earlier traffic (validation period). **BB** (black-box): a surrogate GraphIDS
# trained by the attacker on 15 % of benign traffic plus its own attack flows, with its own threshold, and estimated statistics.

# %%
IPS = pd.Index(pd.unique(pd.concat([test_raw[SRC], test_raw[DST]], ignore_index=True)))   # same node order as build_graph
N_NODES = len(IPS); NEW = N_NODES                  # extra slot: a fresh attacker host with no incoming traffic
F_DIM = len(EDGE_FEATS)
WINDOW = load_hp(ATTACK_PROTOCOL)["window_size"]
assert N_NODES == test_g["num_nodes"]
CTX_PAIRS = test_g["edge_index"].t().contiguous().to(DEVICE)

def node_stats(raw, scale=1.0):
    X = torch.tensor(np.clip(SCALER.transform(raw[EDGE_FEATS]), -10, 10), dtype=torch.float)
    dst = torch.as_tensor(IPS.get_indexer(raw[DST]), dtype=torch.long)
    keep = dst >= 0
    S = torch.zeros(N_NODES + 1, F_DIM).index_add_(0, dst[keep], X[keep])
    n = torch.zeros(N_NODES + 1).index_add_(0, dst[keep], torch.ones(int(keep.sum())))
    return (S * scale).to(DEVICE), (n * scale).to(DEVICE)

def h_nodes(model, S, n):
    return model.encoder.relu(model.encoder.fc_neigh(S / n.clamp(min=1).unsqueeze(1)))

def z_pairs(model, h, pairs):
    return model.encoder.fc_edge(torch.cat([h[pairs[:, 0]], h[pairs[:, 1]]], 1))

def eot_scores(model, h, obj, n_rep=None, window=None, chunk=None):
    """Mean reconstruction error of each (src, dst) pair over random windows of real context flows."""
    n_rep = n_rep or P5["n_rep"]; chunk = chunk or P5["chunk"]; window = window or WINDOW
    zo = z_pairs(model, h, obj); outs = []
    for s in range(0, len(obj), chunk):
        zc_obj = zo[s:s + chunk]; m = len(zc_obj)
        ctx = CTX_PAIRS[torch.randint(0, len(CTX_PAIRS), (n_rep * (window - m),), device=DEVICE)]
        zc = z_pairs(model, h, ctx).view(n_rep, window - m, -1)
        x = torch.cat([zc_obj.unsqueeze(0).expand(n_rep, -1, -1), zc], 1)
        outs.append(((model.transformer(x) - x) ** 2).mean(-1)[:, :m].mean(0))
    return torch.cat(outs)

for p in GRAPHIDS.model.parameters():
    p.requires_grad_(False)
GRAPHIDS.model.eval()

# Target pairs (all 499 targets collapse to a few host pairs)
TG = test_raw.iloc[TARGETS]
_tp = pd.DataFrame({"u": IPS.get_indexer(TG[SRC]), "v": IPS.get_indexer(TG[DST])})
_tpc = _tp.value_counts().reset_index(name="count")
TGT_PAIRS = torch.tensor(_tpc[["u", "v"]].to_numpy(), device=DEVICE)
TGT_W = torch.tensor(_tpc["count"].to_numpy(), dtype=torch.float, device=DEVICE)
U_IDS, V_IDS = sorted(map(int, _tp["u"].unique())), sorted(map(int, _tp["v"].unique()))
SRC_CANDS = sorted(int(i) for i in set(IPS.get_indexer(ATTACKER_HOSTS)) - {-1}) + [NEW]
TGT_TIMES = {}
if IS_V3:
    for w in set(U_IDS) | set(V_IDS):
        ip = IPS[w]; TGT_TIMES[w] = TG.loc[(TG[SRC] == ip) | (TG[DST] == ip), TS_START].to_numpy()
print(f"{len(TARGETS)} target flows -> {len(TGT_PAIRS)} host pairs | attacker hosts as endpoints: {len(U_IDS)} | victims: {len(V_IDS)}")

# Candidate records: real benign flows from the training period (problem-space realisable)
_rng = np.random.default_rng(ATTACK_SEED)
CAND_RAW = DONOR_BEN.iloc[_rng.choice(len(DONOR_BEN), min(P5["n_cand"], len(DONOR_BEN)), replace=False)].reset_index(drop=True)
_tmp = CAND_RAW.copy()
if "L4_SRC_PORT" in _tmp:
    _tmp["L4_SRC_PORT"] = sum(EPHEMERAL) / 2          # injected flows get a fresh ephemeral source port
CAND_X = torch.tensor(np.clip(SCALER.transform(_tmp[EDGE_FEATS]), -10, 10), dtype=torch.float, device=DEVICE)

# Sanity check: the differentiable path reproduces the detector's scores on the clean graph
S_EXACT, N_EXACT = node_stats(test_raw)
with torch.no_grad():
    r_pred = eot_scores(GRAPHIDS.model, h_nodes(GRAPHIDS.model, S_EXACT, N_EXACT), TGT_PAIRS, n_rep=16).cpu().numpy()
r_true = pd.Series(s0[TARGETS]).groupby([_tp["u"].values, _tp["v"].values]).mean()
r_true = r_true.reindex(list(map(tuple, _tpc[["u", "v"]].to_numpy()))).to_numpy()
chk = {"spearman": float(spearmanr(r_pred, r_true).correlation) if len(r_pred) > 2 else np.nan,
       "median_ratio_pred_to_true": float(np.median(r_pred / r_true))}
save_json(chk, RUN_DIR / "results" / "phase5_differentiable_path_check.json")
print("Differentiable path vs detector on target pairs:", chk)

# %% [markdown]
# ### 5.2 Black-box surrogate (trained once, saved to Drive)
# The attacker trains its own GraphIDS with the official training function on 15 % of the benign training traffic plus a
# 5 % validation sample in which it knows which flows are its own attacks. It never sees the defender's weights or threshold.

# %%
class _NullRun:
    def log(self, *a, **k):
        pass

def train_surrogate(sur_seed=1000):
    tag = f"{ATTACK_PROTOCOL}_seed{ATTACK_SEED}_sur{sur_seed}"
    ck = RUN_DIR / "checkpoints" / f"Surrogate_{tag}.ckpt"; info_p = RUN_DIR / "results" / f"surrogate_{tag}.json"
    hp = load_hp(ATTACK_PROTOCOL)
    if not info_p.exists():
        set_seed(sur_seed)
        ds = NetFlowDataset(name=DATASET, data_dir=str(work_dir(ATTACK_PROTOCOL, ATTACK_SEED)), fraction=FRACTION,
                            data_type="benign", seed=ATTACK_SEED, split_mode=ATTACK_PROTOCOL)
        rng = np.random.default_rng(sur_seed); tg = ds.train_graph; E = tg.edge_index.shape[1]
        ti = torch.as_tensor(np.sort(rng.choice(E, max(1, int(P5["sur_frac"] * E)), replace=False)))
        tr = Data(x=tg.x, edge_index=tg.edge_index[:, ti], edge_attr=tg.edge_attr[ti], edge_labels=tg.edge_labels[ti], num_nodes=tg.num_nodes)
        mixed = torch.load(split_dir(ATTACK_PROTOCOL, ATTACK_SEED) / "train_mixed_graph.pt", weights_only=False)
        Em = mixed["edge_index"].shape[1]
        vi = torch.as_tensor(np.sort(rng.choice(Em, max(1, int(0.05 * Em)), replace=False)))
        va = Data(x=torch.ones(mixed["num_nodes"], F_DIM), edge_index=mixed["edge_index"][:, vi], edge_attr=mixed["edge_attr"][vi],
                  edge_labels=mixed["y"][vi], num_nodes=mixed["num_nodes"])
        del ds, mixed
        bs = hp["batch_size"]
        while bs > 256 and bs * 4 > min(len(ti), len(vi)):
            bs //= 2
        fan = [hp["fanout"]] if hp["fanout"] != -1 else [-1]
        mk = lambda d: LinkNeighborLoader(d, num_neighbors=fan, edge_label_index=d.edge_index, edge_label=d.edge_labels,
                                          batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
        model = GraphIDS(ndim_in=F_DIM, edim_in=F_DIM, edim_out=hp["edim_out"], embed_dim=hp["ae_embedding_dim"], num_heads=4,
                         num_layers=hp["num_layers"], window_size=hp["window_size"], dropout=hp["dropout"], ae_dropout=hp["ae_dropout"],
                         positional_encoding=hp["positional_encoding"], agg_type=hp["agg_type"], mask_ratio=hp["mask_ratio"],
                         ae_feedforward_dim=hp.get("ae_feedforward_dim", 256)).to(DEVICE)
        opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "weight_decay": hp["weight_decay"]},
                                 {"params": model.transformer.parameters(), "weight_decay": hp["ae_weight_decay"]}], lr=hp["learning_rate"])
        start = model.load_checkpoint(str(ck), opt)[0] if ck.exists() else 0
        t0 = time.time()
        model, thr = official_train(model, hp["window_size"], hp["step_percent"], hp["ae_batch_size"], mk(tr), mk(va), start,
                                    P5["sur_epochs"], opt, _NullRun(), P5["sur_patience"], str(ck), device=DEVICE)
        save_json({"threshold": float(thr), "train_flows": int(len(ti)), "val_flows": int(len(vi)), "batch_size": bs,
                   "train_min": round((time.time() - t0) / 60, 1)}, info_p)
        del model; free_mem()
    sur = GraphIDSDetector(ck, hp, F_DIM); sur.name = "Surrogate"; sur.threshold = load_json(info_p)["threshold"]
    for p in sur.model.parameters():
        p.requires_grad_(False)
    return sur

# An ensemble of surrogates: optimising the attack against several independently trained models (ensemble transfer)
# gives a far more reliable black-box attack than a single surrogate whose per-flow ranking may not match the target.
SURROGATES = [train_surrogate(1000 + i) for i in range(P5["n_surrogates"])]
SURROGATE = SURROGATES[0]
fid_p = RUN_DIR / "results" / "phase5_surrogate_fidelity.json"
if not fid_p.exists():
    fid = {"n_surrogates": len(SURROGATES), "true_threshold": GRAPHIDS.threshold, "members": []}
    for k, sur in enumerate(SURROGATES):
        ss = sur.score(test_g, seed=0)
        fid["members"].append({"surrogate": k, "test_pr_auc": float(average_precision_score(test_g["y"].numpy(), ss)),
                               "spearman_with_true_model": float(spearmanr(ss, s0).correlation), "threshold": sur.threshold})
    fid["mean_spearman_with_true_model"] = float(np.mean([m["spearman_with_true_model"] for m in fid["members"]]))
    save_json(fid, fid_p)
print("Surrogate fidelity:", load_json(fid_p))

# %% [markdown]
# ### 5.3 ReCamo implementation

# %%
STATS = {"exact": (S_EXACT, N_EXACT, test_raw),
         "estimated": (*node_stats(val_raw, scale=len(test_raw) / len(val_raw)), val_raw)}
SETTINGS = {"WB": ([GRAPHIDS], "exact"), "GB": ([GRAPHIDS], "estimated"), "BB": (SURROGATES, "estimated")}

def collateral_pairs(model, thr, S0, n0, W, obs_raw, max_pairs=256):
    """Benign host pairs touching a controlled host that are currently NOT flagged (we must not create new alarms)."""
    b = obs_raw[obs_raw["Label"] == 0]
    d = pd.DataFrame({"s": IPS.get_indexer(b[SRC]), "t": IPS.get_indexer(b[DST])})
    d = d[(d["s"] >= 0) & (d["t"] >= 0) & (d["s"].isin(W) | d["t"].isin(W))]
    cnt = d.groupby(["s", "t"]).size().reset_index(name="count")
    tset = set(map(tuple, TGT_PAIRS.cpu().numpy().tolist()))
    keep_mask = np.array([(int(a), int(c)) not in tset for a, c in zip(cnt["s"], cnt["t"])], dtype=bool)
    cnt = cnt.loc[keep_mask].nlargest(max_pairs, "count")
    if cnt.empty:
        return torch.zeros(0, 2, dtype=torch.long, device=DEVICE), torch.zeros(0, device=DEVICE)
    pairs = torch.tensor(cnt[["s", "t"]].to_numpy(), device=DEVICE)
    with torch.no_grad():
        r = eot_scores(model, h_nodes(model, S0, n0), pairs, n_rep=8)
    keep = r < thr
    return pairs[keep], torch.tensor(cnt["count"].to_numpy(), dtype=torch.float, device=DEVICE)[keep]

def recamo(budget, dets, stats, W, lam_inj, lam_col, seed=0):
    """dets is a list of attacker models; the objective is averaged over them (a single-element list is plain white/gray box,
    several elements is ensemble-transfer black box). Evaluation later is always against the true model."""
    set_seed(seed)
    if not isinstance(dets, (list, tuple)):
        dets = [dets]
    S0, n0, obs_raw = STATS[stats]
    K, nW = len(CAND_X), len(W); Wt = torch.tensor(W, device=DEVICE)
    taus = [math.log(d.threshold * (1 - P5["margin"])) for d in dets]
    inj_pairs = torch.tensor([(s, w) for w in W for s in SRC_CANDS], device=DEVICE)
    inj_ok = torch.tensor([[s != w for s in SRC_CANDS] for w in W], device=DEVICE)
    col = [collateral_pairs(d.model, d.threshold, S0, n0, W, obs_raw) for d in dets]
    theta = (0.01 * torch.randn(nW * K + 1, device=DEVICE)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=P5["lr"])
    wT = TGT_W.clone()

    def stats_with(c):
        return S0.index_add(0, Wt, c @ CAND_X), n0.index_add(0, Wt, c.sum(1))

    def loss_fn(c):
        S1, n1 = stats_with(c); tot = torch.zeros((), device=DEVICE)
        for d, tau, (cp, cw) in zip(dets, taus, col):
            obj = torch.cat([TGT_PAIRS, inj_pairs, cp])
            r = eot_scores(d.model, h_nodes(d.model, S1, n1), obj).clamp_min(1e-12).log()
            sT, sI, sC = r[:len(TGT_PAIRS)], r[len(TGT_PAIRS):len(TGT_PAIRS) + len(inj_pairs)].view(nW, -1), r[len(TGT_PAIRS) + len(inj_pairs):]
            LT = (wT * F.relu(sT - tau)).sum() / wT.sum()
            LI = (c.sum(1) / budget * F.relu(sI.masked_fill(~inj_ok, 1e9).min(1).values - tau)).sum()
            LC = (cw * F.relu(sC - tau)).sum() / cw.sum() if len(cw) else torch.zeros((), device=DEVICE)
            tot = tot + LT + lam_inj * LI + lam_col * LC
        return tot / len(dets)

    def discretize():
        cf = budget * torch.softmax(theta.detach(), 0)
        fl = torch.floor(cf); rem = int(round(budget - fl.sum().item()))
        if rem > 0:
            fl[torch.argsort(cf - fl, descending=True)[:rem]] += 1
        return fl[:-1].view(nW, K)

    def still_detected(counts):   # share of targets still flagged by the attacker's own models (mean over the ensemble)
        with torch.no_grad():
            S1, n1 = stats_with(counts)
            flags = torch.stack([eot_scores(d.model, h_nodes(d.model, S1, n1), TGT_PAIRS, n_rep=8) > d.threshold for d in dets])
        return flags.float().mean(0) > 0.5

    t0 = time.time()
    for rnd in range(P5["rounds"]):
        for _ in range(P5["steps"] if rnd == 0 else P5["steps"] // 2):
            loss = loss_fn(budget * torch.softmax(theta, 0)[:-1].view(nW, K))
            opt.zero_grad(); loss.backward(); opt.step()
        counts = discretize(); still = still_detected(counts)
        if not still.any():
            break
        wT = torch.where(still, wT * 5, wT)
    d0 = dets[0]
    with torch.no_grad():   # each injected flow is sent from the controlled host that makes it look most normal to surrogate 0
        h0 = h_nodes(d0.model, *stats_with(counts))
        rI = eot_scores(d0.model, h0, inj_pairs, n_rep=8).view(nW, -1).masked_fill(~inj_ok, float("inf"))
        best_src = [SRC_CANDS[i] for i in rI.argmin(1).tolist()]
        pred_hidden = float((TGT_W * (~still).float()).sum() / TGT_W.sum())
    return counts.cpu().numpy(), best_src, {"opt_s": round(time.time() - t0, 1), "used_flows": int(counts.sum()),
                                           "attacker_predicted_asr": pred_hidden, "rounds": rnd + 1, "n_attacker_models": len(dets)}

def realise(counts, best_src, W, rng):
    rows, src, dst, tref = [], [], [], []
    for wi, w in enumerate(W):
        s = best_src[wi]
        s_ip = IPS[s] if s != NEW else f"{NEW_NODE_PREFIX}9.{wi + 1}"
        for j in np.nonzero(counts[wi])[0]:
            c = int(counts[wi, j]); rows += [j] * c; src += [s_ip] * c; dst += [IPS[w]] * c
            tref += list(rng.choice(TGT_TIMES[w], c)) if IS_V3 else [0] * c
    if not rows:
        return CAND_RAW.iloc[:0].assign(Attack="Injected", Label=1)
    return make_flows(CAND_RAW.iloc[rows].reset_index(drop=True), src, dst, np.array(tref), rng)

# %% [markdown]
# ### 5.4 Exact evaluation (same targets, metrics and window seeds as Phase 4, plus alert counts)

# %%
Y_ORIG = test_raw["Label"].to_numpy(); BEN = Y_ORIG == 0
CLEAN0 = {d.name: d.score(test_g, seed=0) for d in DETECTORS}
_clean_rep = {}
def clean_rep(det, rep):
    if (det.name, rep) not in _clean_rep:
        _clean_rep[(det.name, rep)] = det.score(test_g, seed=rep + 1)
    return _clean_rep[(det.name, rep)]

def evaluate(pert, rep):
    g = build_graph(pert, SCALER)
    inj = pert["_injected"].to_numpy(); orig_pos = pert["_orig"].to_numpy()
    order = np.argsort(np.where(inj, np.iinfo(np.int64).max, orig_pos), kind="stable")[: (~inj).sum()]
    rows = []
    for det in DETECTORS:
        s = det.score(g, seed=rep + 1); so = s[order]; thr = det.threshold
        before = CLEAN0[det.name][TARGETS] > thr; after = so[TARGETS] > thr
        m = metrics(so, Y_ORIG, thr)
        new_fp = int(((so > thr) & BEN).sum() - ((clean_rep(det, rep) > thr) & BEN).sum())
        inj_flag = int((s[inj] > thr).sum())
        rows.append({"detector": det.name, "asr": float((~after[before]).mean()) if before.any() else np.nan,
                     "recall_all": m["recall"], "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"], "fpr_collateral": m["fpr"],
                     "injected": int(inj.sum()), "injected_flagged": inj_flag, "new_benign_fp": new_fp,
                     "new_alerts": max(new_fp, 0) + inj_flag, "hidden_targets": int((~after & before).sum())})
    return rows

# %% [markdown]
# ### 5.5 Run the attack grid (resumable: injected flows and results are saved after every configuration)

# %%
P5_RES = RUN_DIR / "results" / f"phase5_results_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.csv"
ATK_DIR = RUN_DIR / "attacks"; ATK_DIR.mkdir(exist_ok=True)
p5 = pd.read_csv(P5_RES) if P5_RES.exists() else pd.DataFrame(columns=["method", "setting", "budget", "rep", "detector"])
p5_keys = set(zip(p5["method"], p5["setting"], p5["budget"].astype(int), p5["rep"].astype(int), p5["detector"]))
p5_rows = p5.to_dict("records")
W_FULL = sorted(set(U_IDS) | set(V_IDS))
RUNS = [("ReCamo", st, B, W_FULL, P5["lambda_inj"], P5["lambda_col"]) for st in SETTINGS for B in P5["budgets"]]
RUNS += [(name, "WB", B, W, li, lc) for B in P5["ablation_budgets"] for name, W, li, lc in [
    ("ReCamo-noStealth", W_FULL, 0.0, 0.0), ("ReCamo-victimOnly", V_IDS, P5["lambda_inj"], P5["lambda_col"]),
    ("ReCamo-attackerOnly", U_IDS, P5["lambda_inj"], P5["lambda_col"])]]

t_start = time.time()
for i, (method, setting, B, W, li, lc) in enumerate(RUNS):
    if all((method, setting, B, rep, d.name) in p5_keys for rep in range(N_REPS) for d in DETECTORS):
        continue
    inj_path = ATK_DIR / f"{method}_{setting}_B{B}.parquet"; meta_path = ATK_DIR / f"{method}_{setting}_B{B}.json"
    if inj_path.exists():
        inj_df, meta = pd.read_parquet(inj_path), load_json(meta_path)
    else:
        det_a, stats = SETTINGS[setting]
        counts, best_src, meta = recamo(B, det_a, stats, W, li, lc, seed=B)
        inj_df = realise(counts, best_src, W, np.random.default_rng(B))
        save_df(inj_df, inj_path); save_json(meta, meta_path)
    pert = assemble(test_raw, inj_df)
    allowed = set(ATTACKER_HOSTS) | {ip for ip in inj_df[SRC].unique() if str(ip).startswith(NEW_NODE_PREFIX)}
    check_constraints(pert, test_raw, allowed)
    for rep in range(N_REPS):
        if all((method, setting, B, rep, d.name) in p5_keys for d in DETECTORS):
            continue
        for r in evaluate(pert, rep):
            p5_rows.append({"method": method, "setting": setting, "budget": B, "rep": rep, **meta, **r})
            p5_keys.add((method, setting, B, rep, r["detector"]))
        save_df(pd.DataFrame(p5_rows), P5_RES)
    g_asr = np.mean([r["asr"] for r in p5_rows if r["method"] == method and r["setting"] == setting and r["budget"] == B and r["detector"] == "GraphIDS"])
    g_al = np.mean([r["new_alerts"] for r in p5_rows if r["method"] == method and r["setting"] == setting and r["budget"] == B and r["detector"] == "GraphIDS"])
    print(f"[{i+1}/{len(RUNS)}] {method:20s} {setting}  B={B:<6d} used={meta['used_flows']:<6d} GraphIDS ASR={g_asr:.3f}  "
          f"new alerts={g_al:.0f}  (opt {meta['opt_s']}s, total {(time.time()-t_start)/60:.1f} min)")
    del pert; free_mem()
print("Phase 5 grid complete")

# %% [markdown]
# ### 5.6 Results: ReCamo vs the Phase 4 attacks

# %%
p5 = pd.read_csv(P5_RES)
p4 = pd.read_csv(res_path)
p4 = p4[p4["attack"].isin(["AddNode", "C2x-B", "RandInj-LD"])].copy()
n_ben = int(BEN.sum())
fpr0 = {k: float((v[BEN] > d.threshold).mean()) for d in DETECTORS for k, v in [(d.name, CLEAN0[d.name])]}
p4["method"], p4["setting"] = p4["attack"], "-"
p4["injected_flagged"] = (p4["injected"] * p4["injected_flag_rate"].fillna(0)).round()
p4["new_benign_fp"] = (n_ben * (p4["fpr_collateral"] - p4["detector"].map(fpr0))).round()
p4["new_alerts"] = p4["new_benign_fp"].clip(lower=0) + p4["injected_flagged"]
cols = ["method", "setting", "detector", "injected", "asr", "new_alerts", "injected_flagged", "new_benign_fp", "recall_all", "fpr_collateral"]
allres = pd.concat([p4[cols], p5[cols]], ignore_index=True)
allres["label"] = np.where(allres["setting"] == "-", allres["method"], allres["method"] + " (" + allres["setting"] + ")")
curve = allres.groupby(["label", "detector", "injected"]).agg(asr=("asr", "mean"), asr_std=("asr", "std"),
                                                             new_alerts=("new_alerts", "mean")).reset_index()
curve["inj_bin"] = curve["injected"]
save_df(curve, RUN_DIR / "tables" / "table5_asr_vs_injected_all_detectors.csv")

main_labels = ["ReCamo (WB)", "ReCamo (GB)", "ReCamo (BB)", "AddNode", "C2x-B", "RandInj-LD"]
pal = dict(zip(main_labels, ["#C44E52", "#DD8452", "#8172B3", "#4C72B0", "#55A868", "#937860"]))
gi = curve[curve["detector"] == "GraphIDS"]
# ReCamo rows can have slightly different realised counts per rep; aggregate by planned budget for the plot
gre = p5[(p5["detector"] == "GraphIDS") & (p5["method"] == "ReCamo")].groupby(["setting", "budget"]).agg(
    injected=("injected", "mean"), asr=("asr", "mean"), asr_std=("asr", "std"), new_alerts=("new_alerts", "mean")).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for lab in main_labels:
    if lab.startswith("ReCamo"):
        sub = gre[gre["setting"] == lab[-3:-1]]
    else:
        sub = gi[gi["label"] == lab].groupby("injected")[["asr", "asr_std", "new_alerts"]].mean().reset_index()
    if sub.empty:
        continue
    sub = sub.sort_values("injected")
    ls_ = "-" if lab.startswith("ReCamo") else "--"
    axes[0].errorbar(sub["injected"], sub["asr"], yerr=sub["asr_std"].fillna(0), marker="o", ms=3, capsize=2, ls=ls_, color=pal[lab], label=lab)
    axes[1].plot(sub["injected"], sub["new_alerts"] + 1, marker="o", ms=3, ls=ls_, color=pal[lab], label=lab)
axes[0].set_xscale("log"); axes[0].set_xlabel("Injected flows (total)"); axes[0].set_ylabel("Attack success rate on GraphIDS")
axes[0].set_ylim(-0.03, 1.03); axes[0].set_title("Evasion vs injection budget")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("Injected flows (total)")
axes[1].set_ylabel("New alerts raised + 1 (log)"); axes[1].set_title("Visibility: alerts the attack itself causes")
axes[1].legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout(); savefig(fig, "fig5_recamo_vs_baselines"); plt.show()

# Efficiency table: smallest budget reaching >= 90 % ASR on GraphIDS, and the alerts it costs
def min_budget(sub, level=0.9):
    sub = sub.sort_values("injected"); ok = sub[sub["asr"] >= level]
    return (int(ok.iloc[0]["injected"]), float(ok.iloc[0]["asr"]), float(ok.iloc[0]["new_alerts"])) if len(ok) else (np.nan, float(sub["asr"].max()), np.nan)
eff = []
for lab in main_labels:
    sub = gre[gre["setting"] == lab[-3:-1]] if lab.startswith("ReCamo") else gi[gi["label"] == lab].groupby("injected")[["asr", "new_alerts"]].mean().reset_index()
    if sub.empty:
        continue
    b, a, al = min_budget(sub)
    eff.append({"attack": lab, "min_injected_for_90pct_ASR": b, "ASR_there (or best)": round(a, 3), "new_alerts_there": al,
                "alerts_per_hidden_target": round(al / (a * len(TARGETS)), 3) if b == b else np.nan})
eff = pd.DataFrame(eff); save_df(eff, RUN_DIR / "tables" / "table5_attack_efficiency.csv")
print("Smallest injection reaching >= 90 % ASR on GraphIDS:"); print(eff.to_string(index=False))

# %% [markdown]
# ### 5.7 Transferability to the other detectors, and ablations

# %%
tr = p5[(p5["method"] == "ReCamo") & (p5["setting"] == "WB")].pivot_table(index="budget", columns="detector", values="asr", aggfunc="mean")
save_df(tr.reset_index(), RUN_DIR / "tables" / "table5_transfer_asr.csv")
fig, ax = plt.subplots(figsize=(1.3 * tr.shape[1] + 2, 0.35 * tr.shape[0] + 1.5))
im = ax.imshow(tr.to_numpy(dtype=float), cmap="Reds", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(tr.shape[1])); ax.set_xticklabels(tr.columns, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(tr.shape[0])); ax.set_yticklabels(tr.index); ax.set_ylabel("Budget B (injected flows)")
for (r_, c_), v in np.ndenumerate(tr.to_numpy(dtype=float)):
    if v == v:
        ax.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
plt.colorbar(im, ax=ax, label="ASR"); ax.set_title("ReCamo (WB, optimised on GraphIDS): ASR on every detector")
savefig(fig, "fig5_transfer_heatmap"); plt.show()

abl = p5[(p5["detector"] == "GraphIDS") & (p5["setting"] == "WB") & (p5["budget"].isin(P5["ablation_budgets"]))]
abl = abl.groupby(["method", "budget"])[["asr", "new_alerts", "injected_flagged", "new_benign_fp", "used_flows"]].mean().round(3).reset_index()
save_df(abl, RUN_DIR / "tables" / "table5_ablation.csv")
print("Ablation (white-box, GraphIDS):"); print(abl.to_string(index=False))

# %% [markdown]
# ### 5.8 Summary for the paper

# %%
summary5 = {"pair_level_insight": pair_insight, "differentiable_path_check": chk, "surrogate_fidelity": load_json(fid_p),
            "efficiency_table": eff.to_dict("records"), "ablation": abl.to_dict("records"),
            "transfer_asr_at_max_budget": tr.iloc[-1].round(3).to_dict() if len(tr) else {}}
save_json(summary5, RUN_DIR / "results" / "phase5_summary.json")
print(json.dumps(summary5, indent=2, default=str)[:4000])
print("\nAll Phase 5 outputs are in:", RUN_DIR)

# %% [markdown]
# ## Phase 6: Label-free robust GraphIDS (defenses)
#
# ReCamo works because a host embedding is the **mean of all incoming flows**, so whoever sends more flows controls it.
# Two drop-in replacements for that aggregation are trained exactly like GraphIDS (benign flows only, same hyper-parameters,
# same official training function, no attack labels in the objective):
#
# | Defense | Host aggregation | Why it resists camouflage |
# |---|---|---|
# | **GraphIDS-SrcNorm** | mean over *sender hosts* of each sender's mean flow | every sender counts once, so flow volume buys nothing; influence requires new hosts (Sybil cost) |
# | **GraphIDS-Median** | coordinate-wise median of incoming flows | shifting a median needs a large share of all incoming flows, not a few hundred |
#
# Training both takes roughly as long as GraphIDS itself (checkpointed to Drive, resumes after a disconnect).

# %%
from torch_geometric.utils import scatter as pyg_scatter

DEF = {"kinds": ["SrcNorm", "Median"], "epochs": None, "patience": None}   # None = same as the GraphIDS config
if SMOKE_TEST:
    DEF.update(epochs=2, patience=2)

def scatter_median(x, index, n):
    """Coordinate-wise lower median of the rows of x grouped by index (empty groups -> 0)."""
    E, Fd = x.shape
    if E == 0:
        return x.new_zeros(n, Fd)
    xs, perm = x.sort(0)
    idx = index[perm]
    _, p2 = idx.sort(dim=0, stable=True)
    xs = xs.gather(0, p2)
    count = torch.bincount(index, minlength=n)
    start = torch.cumsum(count, 0) - count
    pos = (start + (count - 1).clamp(min=0) // 2).clamp(max=E - 1)
    return xs.gather(0, pos.unsqueeze(1).expand(-1, Fd)) * (count > 0).unsqueeze(1).to(x.dtype)

class SrcNormSAGE(SAGELayer):
    """Host embedding = mean over sender hosts of the per-sender mean flow (each sender counts once)."""
    def node_agg(self, edge_index, edge_attr, num_nodes):
        n = int(num_nodes); src, dst = edge_index[0], edge_index[1]
        uniq, inv = torch.unique(src * n + dst, return_inverse=True)
        pm = pyg_scatter(edge_attr, inv, dim=0, dim_size=len(uniq), reduce="mean")
        return pyg_scatter(pm, uniq % n, dim=0, dim_size=n, reduce="mean")

    def forward(self, edge_index, edge_attr, edge_couples, num_nodes):
        h = self.relu(self.fc_neigh(self.node_agg(edge_index, edge_attr, num_nodes)))
        return self.dropout(self.fc_edge(torch.cat([h[edge_couples[:, 0]], h[edge_couples[:, 1]]], 1)))

class MedianSAGE(SrcNormSAGE):
    """Host embedding = coordinate-wise median of incoming flow features."""
    def node_agg(self, edge_index, edge_attr, num_nodes):
        return scatter_median(edge_attr, edge_index[1], int(num_nodes))

DEF_CLASSES = {"SrcNorm": SrcNormSAGE, "Median": MedianSAGE}

if "_orig_sage_node_emb" not in globals():          # let the full-graph scorer use the defense aggregations
    _orig_sage_node_emb = sage_node_emb
    def sage_node_emb(layer, g):
        if hasattr(layer, "node_agg"):
            return layer.relu(layer.fc_neigh(layer.node_agg(g["edge_index"], g["edge_attr"], g["num_nodes"])))
        return _orig_sage_node_emb(layer, g)

def build_graphids(hp):
    return GraphIDS(ndim_in=F_DIM, edim_in=F_DIM, edim_out=hp["edim_out"], embed_dim=hp["ae_embedding_dim"], num_heads=4,
                    num_layers=hp["num_layers"], window_size=hp["window_size"], dropout=hp["dropout"], ae_dropout=hp["ae_dropout"],
                    positional_encoding=hp["positional_encoding"], agg_type=hp["agg_type"], mask_ratio=hp["mask_ratio"],
                    ae_feedforward_dim=hp.get("ae_feedforward_dim", 256)).to(DEVICE)

def train_defense(kind):
    protocol, seed = ATTACK_PROTOCOL, ATTACK_SEED
    ck = RUN_DIR / "checkpoints" / f"GraphIDS-{kind}_{protocol}_seed{seed}.ckpt"
    info_p = RUN_DIR / "results" / f"defense_{kind}_{protocol}_seed{seed}.json"
    hp = load_hp(protocol)
    if not info_p.exists():
        set_seed(seed)
        ds = prepare_split(protocol, seed)
        fan = [hp["fanout"]] if hp["fanout"] != -1 else [-1]
        nw = 2 if IN_COLAB else 0
        mk = lambda d: LinkNeighborLoader(d, num_neighbors=fan, edge_label_index=d.edge_index, edge_label=d.edge_labels,
                                          batch_size=hp["batch_size"], shuffle=True, num_workers=nw, persistent_workers=nw > 0,
                                          pin_memory=DEVICE == "cuda", drop_last=True)
        model = build_graphids(hp); model.encoder.__class__ = DEF_CLASSES[kind]
        opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "weight_decay": hp["weight_decay"]},
                                 {"params": model.transformer.parameters(), "weight_decay": hp["ae_weight_decay"]}], lr=hp["learning_rate"])
        start = model.load_checkpoint(str(ck), opt)[0] if ck.exists() else 0
        if start:
            print(f"Resuming {kind} from epoch {start}")
        t0 = time.time()
        model, thr = official_train(model, hp["window_size"], hp["step_percent"], hp["ae_batch_size"], mk(ds.train_graph), mk(ds.val_graph),
                                    start, DEF["epochs"] or hp["num_epochs"], opt, _NullRun(), DEF["patience"] or hp["patience"],
                                    str(ck), device=DEVICE)
        save_json({"kind": kind, "minibatch_threshold": float(thr), "train_min": round((time.time() - t0) / 60, 1),
                   "best_epoch": int(torch.load(ck, map_location="cpu", weights_only=True)["epoch"])}, info_p)
        del model, ds; free_mem()
    det = GraphIDSDetector(ck, hp, F_DIM); det.model.encoder.__class__ = DEF_CLASSES[kind]; det.name = f"GraphIDS-{kind}"
    for p in det.model.parameters():
        p.requires_grad_(False)
    thr_p = RUN_DIR / "results" / f"defense_{kind}_fullgraph_threshold_{protocol}_seed{seed}.json"
    if not thr_p.exists():   # same full-graph validation threshold rule as GraphIDS
        save_json({"threshold": val_threshold(det.score(val_g, seed=0), val_g["y"].numpy())}, thr_p)
    det.threshold = load_json(thr_p)["threshold"]
    det.train_time_s = 60 * load_json(info_p)["train_min"]
    return det

DEFENSES = {}
for kind in DEF["kinds"]:
    print(f"=== Training / loading GraphIDS-{kind} ===")
    DEFENSES[kind] = train_defense(kind)
DEF_DETS = [GRAPHIDS] + list(DEFENSES.values())

# %% [markdown]
# ### 6.1 Clean performance of the defenses (same test set)

# %%
def6_clean_p = RUN_DIR / "tables" / "table6_clean_defenses.csv"
rows = []
for det in DEF_DETS:
    if det.name not in CLEAN0:
        CLEAN0[det.name] = det.score(test_g, seed=0)
    t0 = time.time(); _ = det.score(test_g, seed=0); dt = time.time() - t0
    m = metrics(CLEAN0[det.name], Y_ORIG, det.threshold)
    rows.append({"detector": det.name, **{k: round(v, 4) for k, v in m.items()}, "inference_s": round(dt, 2),
                 "train_min": round(getattr(det, "train_time_s", np.nan) / 60, 1) if det is not GRAPHIDS
                 else load_json(RUN_DIR / "results" / f"graphids_official_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.json")["wall_time_min"]})
def6_clean = pd.DataFrame(rows); save_df(def6_clean, def6_clean_p)
print(def6_clean.to_string(index=False))

# %% [markdown]
# ### 6.2 Do the defenses stop the existing attacks?
# The Phase 4 baselines are regenerated with the same random seeds (identical injected flows) and the Phase 5 ReCamo
# injections (optimised against plain GraphIDS) are replayed unchanged ("transfer"). All results are saved after every configuration.

# %%
def evaluate_on(dets, pert, rep):
    g = build_graph(pert, SCALER)
    inj = pert["_injected"].to_numpy(); orig_pos = pert["_orig"].to_numpy()
    order = np.argsort(np.where(inj, np.iinfo(np.int64).max, orig_pos), kind="stable")[: (~inj).sum()]
    out = []
    for det in dets:
        if det.name not in CLEAN0:
            CLEAN0[det.name] = det.score(test_g, seed=0)
        s = det.score(g, seed=rep + 1); so = s[order]; thr = det.threshold
        before = CLEAN0[det.name][TARGETS] > thr; after = so[TARGETS] > thr
        m = metrics(so, Y_ORIG, thr)
        new_fp = int(((so > thr) & BEN).sum() - ((clean_rep(det, rep) > thr) & BEN).sum())
        inj_flag = int((s[inj] > thr).sum())
        out.append({"detector": det.name, "asr": float((~after[before]).mean()) if before.any() else np.nan,
                    "recall_all": m["recall"], "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"], "fpr_collateral": m["fpr"],
                    "injected": int(inj.sum()), "injected_flagged": inj_flag, "new_benign_fp": new_fp,
                    "new_alerts": max(new_fp, 0) + inj_flag, "hidden_targets": int((~after & before).sum())})
    return out

def run_grid(configs, res_file, dets):
    """configs: list of (method, setting, budget, make_pert(rep) -> pert, meta). Resumable."""
    res = pd.read_csv(res_file) if Path(res_file).exists() else pd.DataFrame(columns=["method", "setting", "budget", "rep", "detector"])
    keys = set(zip(res["method"], res["setting"], res["budget"].astype(int), res["rep"].astype(int), res["detector"]))
    rows = res.to_dict("records"); t0 = time.time()
    for i, (method, setting, budget, make_pert, meta) in enumerate(configs):
        for rep in range(N_REPS):
            todo = [d for d in dets if (method, setting, budget, rep, d.name) not in keys]
            if not todo:
                continue
            pert = make_pert(rep)
            for r in evaluate_on(todo, pert, rep):
                rows.append({"method": method, "setting": setting, "budget": budget, "rep": rep, **meta, **r})
                keys.add((method, setting, budget, rep, r["detector"]))
            save_df(pd.DataFrame(rows), res_file)
            del pert; free_mem()
        def _m(dn):
            v = [r["asr"] for r in rows if r["method"] == method and r["setting"] == setting and r["budget"] == budget
                 and r["detector"] == dn and r["asr"] == r["asr"]]
            return float(np.mean(v)) if v else float("nan")
        summ = {d.name: _m(d.name) for d in dets}
        print(f"[{i+1}/{len(configs)}] {method:18s} {setting:4s} budget={budget:<6} ASR: " +
              "  ".join(f"{k}={v:.3f}" for k, v in summ.items()) + f"  ({(time.time()-t0)/60:.1f} min)")
    return pd.DataFrame(rows)

P6_RES = RUN_DIR / "results" / f"phase6_results_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.csv"
cfg6 = []
for atk in ["AddNode", "C2x-B", "RandInj-LD"]:
    for k in K_LIST:
        def _mk(rep, atk=atk, k=k):
            pert, info = ATTACKS[atk](test_raw, TARGETS, k, np.random.default_rng(10_000 * rep + k)); return pert
        cfg6.append((atk, "-", k, _mk, {}))
for B in P5["budgets"]:
    pth = ATK_DIR / f"ReCamo_WB_B{B}.parquet"
    if pth.exists():
        cfg6.append(("ReCamo-transfer", "WB", B, lambda rep, pth=pth: assemble(test_raw, pd.read_parquet(pth)), {}))
p6 = run_grid(cfg6, P6_RES, DEF_DETS)
print("Phase 6 grid complete")

# %% [markdown]
# ## Phase 7: Adaptive attacks (the attacker knows the defense)
# A defense only counts if it survives an attacker who knows it. Both attacks are white-box and keep every Phase 5 constraint
# (real benign records, attacker-controlled senders, flows only added, alerts penalised).
#
# * **Adaptive-SrcNorm.** The attacker chooses, for every controlled host $w$, how many flows each of its hosts and each of
#   $H$ *fresh* hosts (new IP addresses, the Sybil budget) sends, and which records. The aggregation is
#   $a_w=\frac{1}{|\mathcal S_w|}\sum_{s\in\mathcal S_w}\bar x_{s\to w}$, which is differentiable in the counts and record mixtures.
#   Sybil budgets $H\in\{0,4,16\}$ fresh hosts per controlled host are evaluated.
# * **Adaptive-Median.** The coordinate-wise median of the incoming flows plus $c_{wj}$ copies of record $d_j$ is found by
#   bisection; its gradient with respect to $c$ uses implicit differentiation of the CDF equation
#   $F_X(t)+\sum_j c_j\sigma((t-d_j)/T)=N/2$, i.e. $\partial t/\partial c_j=(\tfrac12-\sigma_j)/(f_X(t)+G'(t))$.
#
# Both are re-optimised once with higher weight on targets still detected, realised as raw NetFlow rows and re-scored exactly.

# %%
ADAPT = {"budgets": [100, 500, 2500, 12500, 25000], "sybil": [0, 4, 16], "steps": 300, "rounds": 2,
         "T": 0.02, "delta": 0.02, "bisect_iters": 40}
if SMOKE_TEST:
    ADAPT.update(budgets=[500], sybil=[0, 4], steps=40)

A_IDS = sorted(int(i) for i in set(IPS.get_indexer(ATTACKER_HOSTS)) - {-1})
X_TEST = torch.tensor(np.clip(SCALER.transform(test_raw[EDGE_FEATS]), -10, 10), dtype=torch.float, device=DEVICE)
SRC_TEST = torch.as_tensor(IPS.get_indexer(test_raw[SRC]), device=DEVICE)
DST_TEST = torch.as_tensor(IPS.get_indexer(test_raw[DST]), device=DEVICE)

def h_of(model, agg):
    return model.encoder.relu(model.encoder.fc_neigh(agg))

def clean_agg(det):
    with torch.no_grad():
        a = det.model.encoder.node_agg(test_g["edge_index"].to(DEVICE), test_g["edge_attr"].to(DEVICE), N_NODES)
    return torch.cat([a, torch.zeros(1, F_DIM, device=DEVICE)])           # + empty slot for fresh hosts

def adaptive_loss(model, agg, obj, nT, nI, inj_w, col_w, tau, wT, lam_inj=1.0, lam_col=1.0):
    r = eot_scores(model, h_of(model, agg), obj).clamp_min(1e-12).log()
    LT = (wT * F.relu(r[:nT] - tau)).sum() / wT.sum()
    LI = (inj_w * F.relu(r[nT:nT + nI] - tau)).sum() / inj_w.sum().clamp_min(1e-9) if nI else 0.0
    LC = (col_w * F.relu(r[nT + nI:] - tau)).sum() / col_w.sum() if len(col_w) else 0.0
    return LT + lam_inj * LI + lam_col * LC

def collateral_for(det, agg0, W, max_pairs=256):
    b = test_raw[test_raw["Label"] == 0]
    d = pd.DataFrame({"s": IPS.get_indexer(b[SRC]), "t": IPS.get_indexer(b[DST])})
    d = d[d["s"].isin(W) | d["t"].isin(W)]
    cnt = d.groupby(["s", "t"]).size().reset_index(name="count")
    tset = set(map(tuple, TGT_PAIRS.cpu().numpy().tolist()))
    cnt = cnt.loc[np.array([(int(a), int(c)) not in tset for a, c in zip(cnt["s"], cnt["t"])], dtype=bool)].nlargest(max_pairs, "count")
    if cnt.empty:
        return torch.zeros(0, 2, dtype=torch.long, device=DEVICE), torch.zeros(0, device=DEVICE)
    pairs = torch.tensor(cnt[["s", "t"]].to_numpy(), device=DEVICE)
    with torch.no_grad():
        keep = eot_scores(det.model, h_of(det.model, agg0), pairs, n_rep=8) < det.threshold
    return pairs[keep], torch.tensor(cnt["count"].to_numpy(), dtype=torch.float, device=DEVICE)[keep]

def largest_remainder(x, total):
    fl = np.floor(x); rem = int(round(total - fl.sum()))
    if rem > 0:
        fl[np.argsort(-(x - fl))[:rem]] += 1
    return fl.astype(int)

# ---------------- Adaptive attack on GraphIDS-SrcNorm ----------------
def adaptive_srcnorm(det, budget, H, W, seed=0):
    set_seed(seed); model, thr = det.model, det.threshold
    agg0 = clean_agg(det); nW, K = len(W), len(CAND_X)
    mask_w = torch.isin(DST_TEST, torch.tensor(W, device=DEVICE))
    key = SRC_TEST[mask_w] * (N_NODES + 1) + DST_TEST[mask_w]
    uniq, inv = torch.unique(key, return_inverse=True)
    psum = torch.zeros(len(uniq), F_DIM, device=DEVICE).index_add_(0, inv, X_TEST[mask_w])
    pcnt = torch.zeros(len(uniq), device=DEVICE).index_add_(0, inv, torch.ones(int(mask_w.sum()), device=DEVICE))
    ps, pw = (uniq // (N_NODES + 1)).tolist(), (uniq % (N_NODES + 1)).tolist()
    lookup = {(s, w): i for i, (s, w) in enumerate(zip(ps, pw))}
    pm = psum / pcnt.unsqueeze(1)
    tot_pm = torch.zeros(N_NODES + 1, F_DIM, device=DEVICE).index_add_(0, torch.tensor(pw, device=DEVICE), pm)
    n_src = torch.zeros(N_NODES + 1, device=DEVICE).index_add_(0, torch.tensor(pw, device=DEVICE), torch.ones(len(pw), device=DEVICE))
    plan = [(wi, w, s) for wi, w in enumerate(W) for s in A_IDS if s != w] + [(wi, w, NEW) for wi, w in enumerate(W) for _ in range(H)]
    P = len(plan)
    if budget < P:
        return None
    wi_t = torch.tensor([p[0] for p in plan], device=DEVICE)
    old_sum = torch.stack([psum[lookup[(s, w)]] if (s, w) in lookup else torch.zeros(F_DIM, device=DEVICE) for _, w, s in plan])
    old_n = torch.tensor([float(pcnt[lookup[(s, w)]]) if (s, w) in lookup else 0.0 for _, w, s in plan], device=DEVICE)
    exists = old_n > 0
    Wt = torch.tensor(W, device=DEVICE)
    base_sum = tot_pm[Wt] - torch.zeros(nW, F_DIM, device=DEVICE).index_add_(0, wi_t[exists], (old_sum / old_n.clamp(min=1).unsqueeze(1))[exists])
    base_cnt = n_src[Wt] + torch.zeros(nW, device=DEVICE).index_add_(0, wi_t, (~exists).float())
    inj_pairs = torch.tensor([(s, w) for _, w, s in plan], device=DEVICE)
    col_pairs, col_w = collateral_for(det, agg0, W)
    obj = torch.cat([TGT_PAIRS, inj_pairs, col_pairs]); nT, nI = len(TGT_PAIRS), len(inj_pairs)
    tau = math.log(thr * (1 - P5["margin"]))
    th_c = (0.01 * torch.randn(P + 1, device=DEVICE)).requires_grad_()
    th_m = (0.01 * torch.randn(P, K, device=DEVICE)).requires_grad_()
    opt = torch.optim.Adam([th_c, th_m], lr=P5["lr"]); wT = TGT_W.clone()

    def agg_from(c, pi):
        mu = pi @ CAND_X
        pm_new = (old_sum + c.unsqueeze(1) * mu) / (old_n + c).unsqueeze(1)
        rows = (base_sum + torch.zeros(nW, F_DIM, device=DEVICE).index_add(0, wi_t, pm_new)) / base_cnt.unsqueeze(1)
        return agg0.index_copy(0, Wt, rows)

    def counts_now():
        return 1 + (budget - P) * torch.softmax(th_c, 0)[:-1]

    for rnd in range(ADAPT["rounds"]):
        for _ in range(ADAPT["steps"] if rnd == 0 else ADAPT["steps"] // 2):
            c = counts_now(); pi = torch.softmax(th_m, 1)
            loss = adaptive_loss(model, agg_from(c, pi), obj, nT, nI, c / c.sum(), col_w, tau, wT)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            cf = counts_now().cpu().numpy(); pi = torch.softmax(th_m, 1).cpu().numpy()
            cp = 1 + largest_remainder(cf - 1, budget - P)
            cnt = np.stack([largest_remainder(cp[p] * pi[p], cp[p]) for p in range(P)])
            agg_d = agg_from(torch.tensor(cp, dtype=torch.float, device=DEVICE),
                             torch.tensor(cnt / cp[:, None], dtype=torch.float, device=DEVICE))
            still = eot_scores(model, h_of(model, agg_d), TGT_PAIRS, n_rep=8) > thr
        if not still.any():
            break
        wT = torch.where(still, wT * 5, wT)
    rows, src, dst, tref, rng, fresh_i = [], [], [], [], np.random.default_rng(seed), {}
    for p, (wi, w, s) in enumerate(plan):
        if s == NEW:
            fresh_i[wi] = fresh_i.get(wi, 0) + 1
            s_ip = f"{NEW_NODE_PREFIX}{20 + wi}.{fresh_i[wi]}"
        else:
            s_ip = IPS[s]
        for j in np.nonzero(cnt[p])[0]:
            k = int(cnt[p, j]); rows += [j] * k; src += [s_ip] * k; dst += [IPS[w]] * k
            tref += list(rng.choice(TGT_TIMES[w], k)) if IS_V3 else [0] * k
    inj = make_flows(CAND_RAW.iloc[rows].reset_index(drop=True), src, dst, np.array(tref), rng)
    return inj, {"used_flows": int(cnt.sum()), "fresh_hosts": int(H * nW), "rounds": rnd + 1,
                 "attacker_predicted_asr": float((TGT_W * (~still).float()).sum() / TGT_W.sum())}

# ---------------- Adaptive attack on GraphIDS-Median ----------------
def adaptive_median(det, budget, W, seed=0):
    set_seed(seed); model, thr = det.model, det.threshold
    agg0 = clean_agg(det); nW, K = len(W), len(CAND_X); Wt = torch.tensor(W, device=DEVICE)
    Xs = [X_TEST[DST_TEST == w].sort(0).values.t().contiguous() for w in W]      # (F, n_w) sorted per coordinate
    nw = torch.tensor([x.shape[1] for x in Xs], dtype=torch.float, device=DEVICE)
    D = CAND_X; DT = D.t()                                                       # (F, K)
    lo0 = torch.minimum(D.min(0).values, torch.stack([x.min(1).values if x.shape[1] else D.min(0).values for x in Xs]).min(0).values) - 1e-3
    hi0 = torch.maximum(D.max(0).values, torch.stack([x.max(1).values if x.shape[1] else D.max(0).values for x in Xs]).max(0).values) + 1e-3
    T, dl = ADAPT["T"], ADAPT["delta"]

    def cntX(i, t):            # number of incoming flows of node i with value <= t, per coordinate
        return torch.searchsorted(Xs[i], t.unsqueeze(1), right=True).squeeze(1).float() if Xs[i].shape[1] else torch.zeros_like(t)

    def medians(c):
        out = []
        for i in range(nW):
            ci = c[i]; N = nw[i] + ci.sum()
            with torch.no_grad():
                lo, hi = lo0.clone(), hi0.clone()
                for _ in range(ADAPT["bisect_iters"]):
                    mid = (lo + hi) / 2
                    ok = cntX(i, mid) + (ci.unsqueeze(0) * (DT <= mid.unsqueeze(1))).sum(1) >= N / 2
                    hi = torch.where(ok, mid, hi); lo = torch.where(ok, lo, mid)
                t0 = hi
                sig = torch.sigmoid((t0.unsqueeze(1) - DT) / T)
                dens = (cntX(i, t0 + dl) - cntX(i, t0 - dl)) / (2 * dl) + (ci.unsqueeze(0) * sig * (1 - sig)).sum(1) / T + 1.0
            r = N / 2 - (ci.unsqueeze(0) * sig).sum(1)
            out.append(t0 + (r - r.detach()) / dens)                              # value t0, implicit gradient
        return torch.stack(out)

    inj_pairs = torch.tensor([(s, w) for w in W for s in SRC_CANDS], device=DEVICE)
    inj_ok = torch.tensor([[s != w for s in SRC_CANDS] for w in W], device=DEVICE)
    col_pairs, col_w = collateral_for(det, agg0, W)
    obj = torch.cat([TGT_PAIRS, inj_pairs, col_pairs]); nT, nI = len(TGT_PAIRS), len(inj_pairs)
    tau = math.log(thr * (1 - P5["margin"]))
    theta = (0.01 * torch.randn(nW * K + 1, device=DEVICE)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=P5["lr"]); wT = TGT_W.clone()
    for rnd in range(ADAPT["rounds"]):
        for _ in range(ADAPT["steps"] if rnd == 0 else ADAPT["steps"] // 2):
            c = budget * torch.softmax(theta, 0)[:-1].view(nW, K)
            agg = agg0.index_copy(0, Wt, medians(c))
            inj_w = (c.sum(1, keepdim=True) / budget).expand(-1, len(SRC_CANDS)) * inj_ok / inj_ok.sum(1, keepdim=True)
            loss = adaptive_loss(model, agg, obj, nT, nI, inj_w.reshape(-1), col_w, tau, wT)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            cf = (budget * torch.softmax(theta, 0)).cpu().numpy()
            counts = largest_remainder(cf, budget)[:-1].reshape(nW, K)
            ct = torch.tensor(counts, dtype=torch.float, device=DEVICE)
            h = h_of(model, agg0.index_copy(0, Wt, medians(ct)))
            still = eot_scores(model, h, TGT_PAIRS, n_rep=8) > thr
        if not still.any():
            break
        wT = torch.where(still, wT * 5, wT)
    with torch.no_grad():
        rI = eot_scores(model, h, inj_pairs, n_rep=8).view(nW, -1).masked_fill(~inj_ok, float("inf"))
        best_src = [SRC_CANDS[i] for i in rI.argmin(1).tolist()]
    inj = realise(counts, best_src, W, np.random.default_rng(seed))
    return inj, {"used_flows": int(counts.sum()), "fresh_hosts": int(sum(s == NEW for s in best_src)), "rounds": rnd + 1,
                 "attacker_predicted_asr": float((TGT_W * (~still).float()).sum() / TGT_W.sum())}

# %%
P7_RES = RUN_DIR / "results" / f"phase7_results_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.csv"
cfg7 = []
def _adaptive_cfg(name, setting, B, fn):
    inj_p = ATK_DIR / f"{name}_{setting}_B{B}.parquet"; meta_p = ATK_DIR / f"{name}_{setting}_B{B}.json"
    if not meta_p.exists():
        t0 = time.time(); out = fn()
        if out is None:
            save_json({"feasible": False}, meta_p)
        else:
            inj, meta = out; meta["opt_s"] = round(time.time() - t0, 1); meta["feasible"] = True
            check_constraints(assemble(test_raw, inj), test_raw,
                              set(ATTACKER_HOSTS) | {ip for ip in inj[SRC].unique() if str(ip).startswith(NEW_NODE_PREFIX)})
            save_df(inj, inj_p); save_json(meta, meta_p)
        free_mem()
    meta = load_json(meta_p)
    if not meta.get("feasible", True):
        print(f"skip {name} {setting} B={B}: budget smaller than the number of senders it needs")
        return
    cfg7.append((name, setting, B, lambda rep, p=inj_p: assemble(test_raw, pd.read_parquet(p)), meta))

if "SrcNorm" in DEFENSES:
    for H in ADAPT["sybil"]:
        for B in ADAPT["budgets"]:
            _adaptive_cfg("Adaptive-SrcNorm", f"H{H}", B, lambda B=B, H=H: adaptive_srcnorm(DEFENSES["SrcNorm"], B, H, W_FULL, seed=B + H))
if "Median" in DEFENSES:
    for B in ADAPT["budgets"]:
        _adaptive_cfg("Adaptive-Median", "WB", B, lambda B=B: adaptive_median(DEFENSES["Median"], B, W_FULL, seed=B))
p7 = run_grid(cfg7, P7_RES, DEF_DETS)
print("Phase 7 grid complete")

# %% [markdown]
# ## Phase 8: Final evaluation (tables and figures for the paper)
# **Worst-case ASR within a budget**: for every detector and attack family, the highest mean ASR over all configurations whose
# total number of injected flows is at most *B*. Families: AddNode, C2x-B, RandInj-LD (Phase 4 baselines), ReCamo (Phase 5,
# optimised on plain GraphIDS), Adaptive (Phase 7, optimised on the defense being attacked).

# %%
p5 = pd.read_csv(P5_RES); p6 = pd.read_csv(P6_RES)
p7 = pd.read_csv(P7_RES) if P7_RES.exists() else pd.DataFrame(columns=p6.columns)
fam = {"AddNode": "AddNode", "C2x-B": "C2x-B", "RandInj-LD": "RandInj-LD", "ReCamo-transfer": "ReCamo",
       "Adaptive-SrcNorm": "Adaptive", "Adaptive-Median": "Adaptive"}
cols = ["method", "setting", "budget", "detector", "injected", "asr", "new_alerts"]
allr = pd.concat([p6[cols], p7[cols]], ignore_index=True)
allr["family"] = allr["method"].map(fam)
# Adaptive rows only count against the defense they were optimised for (and are shown as transfer elsewhere)
own = {"Adaptive-SrcNorm": "GraphIDS-SrcNorm", "Adaptive-Median": "GraphIDS-Median"}
allr.loc[allr["method"].isin(own) & (allr["detector"] != allr["method"].map(own)), "family"] = "Adaptive (transfer)"
cfg_mean = allr.groupby(["family", "method", "setting", "budget", "detector"]).agg(
    injected=("injected", "mean"), asr=("asr", "mean"), asr_std=("asr", "std"), new_alerts=("new_alerts", "mean")).reset_index()
save_df(cfg_mean, RUN_DIR / "tables" / "table8_all_configurations.csv")

LEVELS = [500, 2500, 25000] if not SMOKE_TEST else [500, 5000]
wc = []
for det in [d.name for d in DEF_DETS]:
    for f in ["AddNode", "C2x-B", "RandInj-LD", "ReCamo", "Adaptive"]:
        sub = cfg_mean[(cfg_mean["detector"] == det) & (cfg_mean["family"] == f)]
        row = {"detector": det, "attack": f}
        for L in LEVELS:
            s = sub[(sub["injected"] <= L) & sub["asr"].notna()]
            if s.empty:
                row[f"ASR<= {L}"] = np.nan; row[f"alerts@{L}"] = np.nan
            else:
                b = s.loc[s["asr"].idxmax()]; row[f"ASR<= {L}"] = round(b["asr"], 3); row[f"alerts@{L}"] = round(b["new_alerts"], 1)
        wc.append(row)
wc = pd.DataFrame(wc)
worst = wc.groupby("detector")[[c for c in wc.columns if c.startswith("ASR")]].max().round(3)
save_df(wc, RUN_DIR / "tables" / "table8_worst_case_asr.csv"); save_df(worst.reset_index(), RUN_DIR / "tables" / "table8_worst_case_any_attack.csv")
print("Worst-case ASR per attack family (budget = total injected flows):"); print(wc.to_string(index=False))
print("\nWorst case over all attacks:"); print(worst.to_string())

# Figure 8.1: ASR vs injected flows, one panel per detector
famc = {"AddNode": "#4C72B0", "C2x-B": "#55A868", "RandInj-LD": "#937860", "ReCamo": "#C44E52", "Adaptive": "#8172B3"}
dnames = [d.name for d in DEF_DETS]
fig, axes = plt.subplots(1, len(dnames), figsize=(4.2 * len(dnames), 3.6), sharey=True)
for ax, dn in zip(np.atleast_1d(axes), dnames):
    for f, col in famc.items():
        sub = cfg_mean[(cfg_mean["detector"] == dn) & (cfg_mean["family"] == f)].dropna(subset=["asr"])
        if sub.empty:
            continue
        env = sub.sort_values("injected").assign(best=lambda d: d["asr"].cummax())    # best ASR achievable up to each budget
        ax.plot(env["injected"], env["best"], marker="o", ms=3, color=col, label=f)
    ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03); ax.set_title(dn, fontsize=9); ax.set_xlabel("Injected flows (total)")
np.atleast_1d(axes)[0].set_ylabel("Worst-case ASR up to budget")
_h = {l: h for ax in np.atleast_1d(axes) for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(list(_h.values()), list(_h.keys()), loc="lower center", ncol=len(_h), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(); savefig(fig, "fig8_robustness_curves"); plt.show()

# Figure 8.2: clean accuracy vs robustness trade-off
mid = LEVELS[1]
fig, ax = plt.subplots(figsize=(4.8, 3.6))
for _, r in def6_clean.iterrows():
    y = worst.loc[r["detector"], f"ASR<= {mid}"] if r["detector"] in worst.index else np.nan
    ax.scatter(r["pr_auc"], y, s=60); ax.annotate(r["detector"], (r["pr_auc"], y), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("Clean PR-AUC"); ax.set_ylabel(f"Worst-case ASR (≤ {mid} injected flows)")
ax.set_title("Accuracy vs robustness"); ax.set_ylim(-0.05, 1.05)
savefig(fig, "fig8_tradeoff"); plt.show()

# Figure 8.3: Sybil cost against SrcNorm
sn = cfg_mean[(cfg_mean["method"] == "Adaptive-SrcNorm") & (cfg_mean["detector"] == "GraphIDS-SrcNorm")]
if not sn.empty:
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for st, sub in sn.dropna(subset=["asr"]).groupby("setting"):
        sub = sub.sort_values("budget"); ax.plot(sub["budget"], sub["asr"], marker="o", ms=3, label=f"{st[1:]} fresh hosts per target host")
    ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("Injected flows (total)"); ax.set_ylabel("ASR")
    ax.set_title("Adaptive attack on GraphIDS-SrcNorm: Sybil cost"); ax.legend(frameon=False, fontsize=8)
    savefig(fig, "fig8_sybil_cost"); plt.show()

summary8 = {"clean": def6_clean.to_dict("records"), "worst_case_any_attack": worst.reset_index().to_dict("records"),
            "worst_case_by_family": wc.to_dict("records")}
save_json(summary8, RUN_DIR / "results" / "phase8_summary.json")

# %% [markdown]
# ## Phase 9: Release bundle
# Writes the environment record, LaTeX versions of the main tables, an auto-generated results summary, and one zip with all
# figures, tables and result files to `GraphIDS_Research/release/`.

# %%
import platform
rel_dir = ROOT / "release"; rel_dir.mkdir(exist_ok=True)
env = {"run_tag": RUN_TAG, "dataset": DATASET, "fraction": FRACTION, "protocol": ATTACK_PROTOCOL, "seed": ATTACK_SEED,
       "graphids_commit": REPO_COMMIT, "python": platform.python_version(), "torch": torch.__version__,
       "torch_geometric": __import__("torch_geometric").__version__, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
       "graphids_config": load_hp(ATTACK_PROTOCOL), "phase4": {"N_TARGETS": N_TARGETS, "K_LIST": K_LIST, "N_REPS": N_REPS},
       "phase5": P5, "phase6": DEF, "phase7": ADAPT}
save_json(env, RUN_DIR / "results" / "environment.json")

def to_tex(df, name, caption):
    try:
        tex = df.to_latex(index=False, float_format="%.3f", caption=caption, label=f"tab:{name}", na_rep="--")
    except Exception:                       # jinja2 missing: fall back to a plain tabular
        tex = df.to_string(index=False)
    (RUN_DIR / "tables" / f"{name}.tex").write_text(tex)

to_tex(pd.read_csv(RUN_DIR / "tables" / "table_clean_performance.csv"), "tex_clean_baselines", "Clean detection performance.")
to_tex(def6_clean, "tex_clean_defenses", "Clean performance of GraphIDS and the label-free defenses.")
to_tex(pd.read_csv(RUN_DIR / "tables" / "table5_attack_efficiency.csv"), "tex_attack_efficiency", "Injection needed for 90% ASR on GraphIDS.")
to_tex(wc, "tex_worst_case", "Worst-case attack success rate within an injection budget.")

eff5 = pd.read_csv(RUN_DIR / "tables" / "table5_attack_efficiency.csv")
lines = [f"# Results summary: {RUN_TAG}", "",
         f"* GraphIDS reproduction (official code, commit {REPO_COMMIT[:7]}): see `tables/table_clean_performance.csv`.",
         f"* Host-pair property: {pair_insight['variance_of_log_score_explained_by_host_pair']:.1%} of the variance of log scores is explained by the host pair.",
         "", "## Injection needed for ≥ 90 % ASR on GraphIDS", "", eff5.to_string(index=False),
         "", "## Clean performance of the defenses", "", def6_clean.to_string(index=False),
         "", "## Worst-case ASR (any attack) within budget", "", worst.to_string(), ""]
(RUN_DIR / "RESULTS_SUMMARY.md").write_text("\n".join(lines))

zip_path = rel_dir / f"{RUN_TAG}_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ["figures", "tables", "results", "configs"]:
        for p in (RUN_DIR / sub).glob("*"):
            if p.is_file():
                z.write(p, f"{RUN_TAG}/{sub}/{p.name}")
    z.write(RUN_DIR / "RESULTS_SUMMARY.md", f"{RUN_TAG}/RESULTS_SUMMARY.md")
print("Release bundle:", zip_path, f"({zip_path.stat().st_size/1e6:.1f} MB)")
print("\nNext runs for the paper (same notebook, change the config cell and Run all):")
print("  1. PROTOCOLS = ['temporal']                  -> leakage-free protocol")
print("  2. DATASET = 'NF-CSE-CIC-IDS2018-v3', FRACTION = 0.1   -> larger network")
print("  3. SEEDS = [43], [44]                        -> mean ± std over seeds")

# %% [markdown]
# ## Phase 11: Is the weakness specific to GraphIDS, or general to this family of detectors?
# A reviewer will ask whether ReCamo exploits a general property of graph based flow detectors or only one model. Two
# measurements answer this without retraining anything. First, the share of the variance of each detector's clean scores
# that is explained by the host pair is recomputed for every detector trained in Phase 2 (GraphIDS, the Anomal-E style
# encoder with an isolation forest on top, the supervised E-GraphSAGE, the per-flow feature autoencoder and the per-flow
# isolation forest). A high share means the score is set by the two end hosts rather than by the individual flow, which is
# exactly the property ReCamo exploits. Second, the camouflage injections that were optimised against GraphIDS in Phase 5
# are re-scored by every other detector (transfer), so the attack success rate of a GraphIDS specific attack on an unrelated
# detector can be read directly from the Phase 5 results. Both results are saved to one table.

# %%
if RUN_GENERALITY:
    def var_explained_by_pair(scores):
        s = np.asarray(scores, dtype=float)
        ok = np.isfinite(s)
        if ok.sum() < 3:
            return np.nan
        s = s[ok]; pk = pair_key.values[ok]; mu = s.mean()
        gm = pd.Series(s).groupby(pk).transform("mean").to_numpy()
        ss_tot = float(((s - mu) ** 2).sum())
        return float(((gm - mu) ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan

    def transfer_efficiency(det_name):
        d = p5[(p5["method"] == "ReCamo") & (p5["setting"] == "WB") & (p5["detector"] == det_name)]
        if not len(d):
            return np.nan, np.nan, np.nan
        g = d.groupby("budget").agg(asr=("asr", "mean"), used=("used_flows", "mean"),
                                    na=("new_alerts", "mean")).reset_index().sort_values("budget")
        ok = g[g["asr"] >= 0.9]
        if len(ok):
            r = ok.iloc[0]; return float(r["used"]), float(r["asr"]), float(r["na"])
        r = g.sort_values("asr").iloc[-1]
        return np.nan, float(r["asr"]), float(r["na"])

    p5 = pd.read_csv(P5_RES)
    gen_rows = []
    for det in DETECTORS:
        m = metrics(CLEAN0[det.name], Y_ORIG, det.threshold)
        used, asr, na = transfer_efficiency(det.name)
        gen_rows.append({"detector": det.name, "clean_macro_f1": round(m["macro_f1"], 4),
                         "clean_pr_auc": round(m["pr_auc"], 4),
                         "var_explained_by_host_pair": round(var_explained_by_pair(CLEAN0[det.name]), 4),
                         "recamo_wb_min_flows_90pct_asr": used, "recamo_wb_best_asr": round(asr, 3) if asr == asr else np.nan,
                         "recamo_wb_new_alerts": round(na, 1) if na == na else np.nan})
    gen = pd.DataFrame(gen_rows)
    save_df(gen, RUN_DIR / "tables" / "table11_generality.csv")
    print("=== Generality of the host-pair weakness and of ReCamo (optimised on GraphIDS, evaluated on each detector) ===")
    print(gen.to_string(index=False))
    print("\nGraphIDS alone attacked directly; every other column is transfer from the GraphIDS-optimised injections.")

# %% [markdown]
# ### 11.1 Optional: optimise ReCamo directly against a second graph detector
# The transfer result above is a lower bound on what an attacker who targets the second detector directly could achieve. When
# the flag is on, the camouflage is re-optimised against the Anomal-E style encoder using a differentiable surrogate of its
# anomaly score (distance in embedding space from the benign centroid), while the exact isolation-forest detector is used for
# evaluation. This is heavier and is off by default; the structural and transfer results above stand on their own.

# %%
if RUN_GENERALITY and RUN_SECOND_DETECTOR_DIRECT:
    try:
        anom = next((d for d in DETECTORS if d.name == "Anomal-E-style"), None)
        if anom is None:
            print("Anomal-E-style detector not available; skipping the direct second-detector attack.")
        else:
            enc = anom.enc
            with torch.no_grad():
                ben_emb = torch.tensor(anom.embed(test_g)[Y_ORIG == 0], device=DEVICE)
                centroid = ben_emb.mean(0); cov = ben_emb.var(0).clamp_min(1e-6)
            Wt2 = torch.tensor(sorted(set(U_IDS) | set(V_IDS)), device=DEVICE); nW2 = len(Wt2)

            def emb_pairs(S, n, pairs):
                h = enc.relu(enc.fc_neigh(S / n.clamp(min=1).unsqueeze(1)))
                return enc.fc_edge(torch.cat([h[pairs[:, 0]], h[pairs[:, 1]]], 1))

            def anom_dist(S, n, pairs):   # Mahalanobis-style distance to the benign centroid (surrogate anomaly score)
                z = emb_pairs(S, n, pairs); return (((z - centroid) ** 2) / cov).mean(1)

            d2_rows = []
            for B in (ROBUST_BUDGETS or P5["budgets"]):
                set_seed(B)
                theta = (0.01 * torch.randn(nW2 * len(CAND_X) + 1, device=DEVICE)).requires_grad_()
                opt = torch.optim.Adam([theta], lr=P5["lr"])
                for _ in range(P5["steps"]):
                    c = (B * torch.softmax(theta, 0)[:-1]).view(nW2, len(CAND_X))
                    S1 = S_EXACT.index_add(0, Wt2, c @ CAND_X); n1 = N_EXACT.index_add(0, Wt2, c.sum(1))
                    loss = anom_dist(S1, n1, TGT_PAIRS).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                cf = B * torch.softmax(theta.detach(), 0); fl = torch.floor(cf)
                rem = int(round(B - fl.sum().item()))
                if rem > 0:
                    fl[torch.argsort(cf - fl, descending=True)[:rem]] += 1
                counts = fl[:-1].view(nW2, len(CAND_X)).cpu().numpy()
                with torch.no_grad():
                    S1 = S_EXACT.index_add(0, Wt2, torch.tensor(counts, dtype=torch.float, device=DEVICE) @ CAND_X)
                    n1 = N_EXACT.index_add(0, Wt2, torch.tensor(counts.sum(1), dtype=torch.float, device=DEVICE))
                    best_src = [SRC_CANDS[int(i)] for i in anom_dist(S1, n1,
                               torch.tensor([(s, int(w)) for w in Wt2.tolist() for s in SRC_CANDS], device=DEVICE)
                               ).view(nW2, -1).argmin(1).tolist()]
                inj_df = realise(counts, best_src, Wt2.tolist(), np.random.default_rng(B))
                pert = assemble(test_raw, inj_df)
                s_clean = anom.score(test_g); so = anom.score(build_graph(pert, SCALER))[
                    np.argsort(np.where(pert["_injected"].to_numpy(), np.iinfo(np.int64).max, pert["_orig"].to_numpy()),
                               kind="stable")[: (~pert["_injected"].to_numpy()).sum()]]
                thr = anom.threshold
                before = s_clean[TARGETS] > thr; after = so[TARGETS] > thr
                d2_rows.append({"detector": "Anomal-E-style", "budget": B, "used_flows": int(counts.sum()),
                                "asr_direct": float((~after[before]).mean()) if before.any() else np.nan})
                print(f"  direct attack on Anomal-E  B={B:<6d} used={int(counts.sum()):<6d} ASR={d2_rows[-1]['asr_direct']:.3f}")
                del pert; free_mem()
            save_df(pd.DataFrame(d2_rows), RUN_DIR / "tables" / "table11_direct_second_detector.csv")
    except Exception as e:
        print("Direct second-detector attack skipped (non-fatal):", repr(e))

# %% [markdown]
# ## Phase 12: Robustness of the efficiency result to target choice and injection placement
# The headline efficiency number (how few flows hide the targets) is the easiest result for a reviewer to question, so it is
# re-measured under several independent resamples of the target flows and under different injection placements, all against the
# same trained GraphIDS and without retraining. For each resample the attacker hosts, their victims, or both are used as
# injection points, the camouflage is re-optimised white box at each budget, and the attack success rate against GraphIDS is
# recorded. The minimum number of injected flows that reaches 90% attack success is then reported with its mean, standard
# deviation and worst case over the resamples, which shows whether the efficiency claim is stable or an artefact of one draw.
# On the subsampled larger dataset this is also the place where the very small budget result is stress tested.

# %%
if RUN_ROBUSTNESS:
    def pick_targets(seed, n=None):
        n = n or N_TARGETS
        cs = CLEAN0["GraphIDS"]
        mask = (test_raw["Label"] == 1).to_numpy() & (cs > GRAPHIDS.threshold)
        pool = test_raw.loc[mask]
        if not len(pool):
            return np.array([], dtype=int)
        rng = np.random.default_rng(seed); picks = []
        for c, frac in pool["Attack"].value_counts(normalize=True).items():
            idx = pool.index[pool["Attack"] == c].to_numpy()
            k = min(len(idx), max(1, int(round(frac * n))))
            picks.extend(rng.choice(idx, k, replace=False))
        return np.array(sorted(int(i) for i in picks))

    def recompute_targets(target_rows):
        global TARGETS, TG, TGT_PAIRS, TGT_W, U_IDS, V_IDS, TGT_TIMES
        TARGETS = np.array(sorted(int(r) for r in target_rows))
        TG = test_raw.iloc[TARGETS]
        tp = pd.DataFrame({"u": IPS.get_indexer(TG[SRC]), "v": IPS.get_indexer(TG[DST])})
        tpc = tp.value_counts().reset_index(name="count")
        TGT_PAIRS = torch.tensor(tpc[["u", "v"]].to_numpy(), device=DEVICE)
        TGT_W = torch.tensor(tpc["count"].to_numpy(), dtype=torch.float, device=DEVICE)
        U_IDS = sorted(map(int, tp["u"].unique())); V_IDS = sorted(map(int, tp["v"].unique()))
        TGT_TIMES = {}
        if IS_V3:
            for w in set(U_IDS) | set(V_IDS):
                ip = IPS[w]; TGT_TIMES[w] = TG.loc[(TG[SRC] == ip) | (TG[DST] == ip), TS_START].to_numpy()
        return U_IDS, V_IDS

    def eval_graphids_only(pert, rep):
        g = build_graph(pert, SCALER)
        inj = pert["_injected"].to_numpy(); orig_pos = pert["_orig"].to_numpy()
        order = np.argsort(np.where(inj, np.iinfo(np.int64).max, orig_pos), kind="stable")[: (~inj).sum()]
        det = GRAPHIDS; s = det.score(g, seed=rep + 1); so = s[order]; thr = det.threshold
        before = CLEAN0[det.name][TARGETS] > thr; after = so[TARGETS] > thr
        new_fp = int(((so > thr) & BEN).sum() - ((clean_rep(det, rep) > thr) & BEN).sum())
        inj_flag = int((s[inj] > thr).sum())
        return {"asr": float((~after[before]).mean()) if before.any() else np.nan,
                "new_alerts": max(new_fp, 0) + inj_flag, "injected_flagged": inj_flag}

    P12_RES = RUN_DIR / "results" / f"phase12_robustness_{ATTACK_PROTOCOL}_seed{ATTACK_SEED}.csv"
    budgets12 = ROBUST_BUDGETS or P5["budgets"]
    _saved_targets = TARGETS.copy()
    if P12_RES.exists():
        r12 = pd.read_csv(P12_RES); rows12 = r12.to_dict("records")
        done12 = set(zip(r12["target_seed"], r12["placement"], r12["budget"].astype(int), r12["rep"].astype(int)))
    else:
        rows12, done12 = [], set()

    for tseed in ROBUST_TARGET_SEEDS:
        tgt = pick_targets(tseed)
        if not len(tgt):
            print(f"  target seed {tseed}: no detected malicious flows to hide, skipped"); continue
        u, v = recompute_targets(tgt)
        Wmap = {"both": sorted(set(u) | set(v)), "victimOnly": sorted(v), "attackerOnly": sorted(u)}
        for place in ROBUST_PLACEMENTS:
            W = Wmap.get(place, [])
            if not W:
                continue
            for B in budgets12:
                if all((tseed, place, B, rep) in done12 for rep in range(ROBUST_REPS)):
                    continue
                try:
                    counts, best_src, meta = recamo(B, [GRAPHIDS], "exact", W, P5["lambda_inj"], P5["lambda_col"], seed=B + tseed)
                    inj_df = realise(counts, best_src, W, np.random.default_rng(B + tseed))
                    pert = assemble(test_raw, inj_df)
                    allowed = set(ATTACKER_HOSTS) | {ip for ip in inj_df[SRC].unique() if str(ip).startswith(NEW_NODE_PREFIX)}
                    check_constraints(pert, test_raw, allowed)
                    for rep in range(ROBUST_REPS):
                        if (tseed, place, B, rep) in done12:
                            continue
                        m = eval_graphids_only(pert, rep)
                        rows12.append({"target_seed": tseed, "placement": place, "budget": int(B), "rep": rep,
                                       "n_targets": int(len(tgt)), "used_flows": int(meta["used_flows"]), **m})
                        done12.add((tseed, place, B, rep))
                    save_df(pd.DataFrame(rows12), P12_RES)
                    del pert; free_mem()
                except Exception as e:
                    print("  robustness config failed", (tseed, place, B), "->", repr(e)); continue
        print(f"  target seed {tseed}: {len(tgt)} targets done")

    recompute_targets(_saved_targets)   # restore the canonical targets

    # Summary: minimum injected flows for >= 90% ASR, per placement, across target resamples
    if rows12:
        r12 = pd.DataFrame(rows12)
        per = r12.groupby(["placement", "target_seed", "budget"]).agg(
            asr=("asr", "mean"), used=("used_flows", "mean"), na=("new_alerts", "mean")).reset_index()

        def min_used(sub):
            ok = sub[sub["asr"] >= 0.9].sort_values("budget")
            if len(ok):
                r = ok.iloc[0]; return pd.Series({"min_flows_90": r["used"], "asr": r["asr"], "new_alerts": r["na"]})
            r = sub.sort_values("asr").iloc[-1]
            return pd.Series({"min_flows_90": np.nan, "asr": r["asr"], "new_alerts": r["na"]})

        perseed = per.groupby(["placement", "target_seed"]).apply(min_used).reset_index()
        summ = perseed.groupby("placement").agg(
            min_flows_90_mean=("min_flows_90", "mean"), min_flows_90_std=("min_flows_90", "std"),
            min_flows_90_worst=("min_flows_90", "max"), best_asr_mean=("asr", "mean"),
            new_alerts_mean=("new_alerts", "mean"), n_target_seeds=("target_seed", "nunique")).reset_index()
        save_df(perseed, RUN_DIR / "tables" / "table12_efficiency_per_target_seed.csv")
        save_df(summ, RUN_DIR / "tables" / "table12_efficiency_robustness.csv")
        print("\n=== Efficiency robustness: injected flows for >= 90% ASR on GraphIDS (over target resamples) ===")
        print(summ.round(1).to_string(index=False))

# %% [markdown]
# ## Phase 10: Aggregate across runs (mean ± std over seeds, and across datasets)
# Run this cell in any session after one or more runs have finished. It scans every run folder under `runs/` (each is one
# dataset, protocol and seed), collects the per-run tables, and writes paper-ready mean ± std tables and a combined summary
# to `GraphIDS_Research/release/aggregate/`. It does not retrain or re-attack anything; it only reads results already saved.

# %%
AGG = ROOT / "release" / "aggregate"; AGG.mkdir(parents=True, exist_ok=True)

def _parse_run(run_dir):
    m = re.fullmatch(r"(.+)_seed(\d+)", run_dir.name)
    if not m or not (run_dir / "results").is_dir():
        return None
    return {"dataset_tag": run_dir.parent.name, "protocol": m.group(1), "seed": int(m.group(2)), "dir": run_dir}

runs = [r for r in (_parse_run(d) for d in (ROOT / "runs").glob("*/*") if d.is_dir()) if r]
inv = pd.DataFrame([{k: v for k, v in r.items() if k != "dir"} for r in runs]).sort_values(["dataset_tag", "protocol", "seed"]) if runs else pd.DataFrame()
save_df(inv, AGG / "run_inventory.csv")
print(f"Found {len(runs)} run folder(s):")
print(inv.to_string(index=False) if len(inv) else "  (none yet)")

def collect(fname):
    out = []
    for r in runs:
        p = r["dir"] / "tables" / fname
        if p.exists():
            df = pd.read_csv(p); df["dataset_tag"] = r["dataset_tag"]; df["protocol"] = r["protocol"]; df["seed"] = r["seed"]
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

def mean_std(df, group, metrics):
    metrics = [m for m in metrics if m in df.columns]
    if df.empty or not metrics:
        return pd.DataFrame()
    g = df.groupby(group)[metrics].agg(["mean", "std", "count"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()

# Clean performance of the defenses, averaged over seeds
cd = collect("table6_clean_defenses.csv")
agg_clean = mean_std(cd, ["dataset_tag", "protocol", "detector"], ["macro_f1", "pr_auc", "roc_auc", "recall", "fpr"])
save_df(agg_clean, AGG / "agg_clean_defenses.csv")
if len(agg_clean):
    print("\n=== Clean performance (mean over seeds) ===")
    print(agg_clean[["dataset_tag", "protocol", "detector", "macro_f1_mean", "macro_f1_std", "pr_auc_mean", "pr_auc_std", "macro_f1_count"]].round(4).to_string(index=False))

# ReCamo efficiency, averaged over seeds
ce = collect("table5_attack_efficiency.csv")
agg_eff = mean_std(ce, ["dataset_tag", "protocol", "attack"],
                   ["min_injected_for_90pct_ASR", "ASR_there (or best)", "new_alerts_there", "alerts_per_hidden_target"])
save_df(agg_eff, AGG / "agg_attack_efficiency.csv")
if len(agg_eff):
    print("\n=== Injection for >= 90% ASR on GraphIDS (mean over seeds) ===")
    print(agg_eff.round(2).to_string(index=False))

# Worst-case ASR within budget, averaged over seeds (per attack family, and overall)
cw = collect("table8_worst_case_asr.csv")
if len(cw):
    asr_cols = [c for c in cw.columns if c.startswith("ASR")]
    agg_wc = mean_std(cw, ["dataset_tag", "protocol", "detector", "attack"], asr_cols)
    save_df(agg_wc, AGG / "agg_worst_case_by_family.csv")
    overall = cw.groupby(["dataset_tag", "protocol", "detector", "seed"])[asr_cols].max().reset_index()
    agg_overall = mean_std(overall, ["dataset_tag", "protocol", "detector"], asr_cols)
    save_df(agg_overall, AGG / "agg_worst_case_overall.csv")
    print("\n=== Worst-case ASR over ANY attack, within budget (mean over seeds) ===")
    print(agg_overall.round(3).to_string(index=False))

# Cross-dataset headline: clean PR-AUC and worst-case robustness side by side
if len(cd):
    head = cd.groupby(["dataset_tag", "detector"]).agg(clean_pr_auc=("pr_auc", "mean")).reset_index()
    if len(cw):
        rob = overall.groupby(["dataset_tag", "detector"])[asr_cols].mean().reset_index()
        head = head.merge(rob, on=["dataset_tag", "detector"], how="left")
    save_df(head, AGG / "agg_headline_cross_dataset.csv")

# One combined zip of the aggregate tables
zp = ROOT / "release" / "aggregate_results.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in AGG.glob("*.csv"):
        z.write(p, f"aggregate/{p.name}")
print("\nAggregate tables written to:", AGG)
print("Combined zip:", zp)
print("\nWhen every planned run has finished, send this zip to write the paper. Planned runs:")
print("  - NF-UNSW-NB15-v3, stratified, seeds 42/43/44")
print("  - NF-UNSW-NB15-v3, temporal, seed 42  (leakage-free check)")
print("  - NF-CSE-CIC-IDS2018-v3, stratified, FRACTION=0.1, seed 42  (larger network)")

# %% [markdown]
# ## Phase 13: Extended aggregate (generality, efficiency robustness, and a seed-count audit)
# This reads the per-run tables written by Phases 11 and 12 across every run folder, averages them, and audits how many
# seeds contributed to each protocol so a missing third temporal seed is caught before the paper quotes a temporal number.
# It only reads files already saved; it retrains and re-attacks nothing.

# %%
# Seed-count audit: how many seeds produced each clean-defenses table, per dataset and protocol
if len(cd):
    audit = cd.groupby(["dataset_tag", "protocol"])["seed"].nunique().reset_index(name="n_seeds")
    save_df(audit, AGG / "agg_seed_audit.csv")
    print("\n=== Seed-count audit (clean-defenses table) ===")
    print(audit.to_string(index=False))
    short = audit[(audit["protocol"] == "temporal") & (audit["n_seeds"] < 3)]
    for _, r in short.iterrows():
        print(f"  WARNING: {r['dataset_tag']} temporal has only {r['n_seeds']} seed(s); run the missing seed(s) before quoting temporal means.")

# Generality across runs
cg = collect("table11_generality.csv")
if len(cg):
    agg_gen = mean_std(cg, ["dataset_tag", "protocol", "detector"],
                       ["clean_pr_auc", "var_explained_by_host_pair", "recamo_wb_min_flows_90pct_asr",
                        "recamo_wb_best_asr", "recamo_wb_new_alerts"])
    save_df(agg_gen, AGG / "agg_generality.csv")
    print("\n=== Generality across runs (mean over seeds) ===")
    cols = ["dataset_tag", "protocol", "detector", "var_explained_by_host_pair_mean", "recamo_wb_best_asr_mean"]
    print(agg_gen[[c for c in cols if c in agg_gen.columns]].round(3).to_string(index=False))

# Efficiency robustness across runs
cr = collect("table12_efficiency_robustness.csv")
if len(cr):
    agg_rob = mean_std(cr, ["dataset_tag", "protocol", "placement"],
                       ["min_flows_90_mean", "min_flows_90_worst", "best_asr_mean", "new_alerts_mean"])
    save_df(agg_rob, AGG / "agg_efficiency_robustness.csv")
    print("\n=== Efficiency robustness across runs (flows for >= 90% ASR) ===")
    print(cr.round(1).to_string(index=False))

# Refresh the combined zip so it also carries the new aggregate tables
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in AGG.glob("*.csv"):
        z.write(p, f"aggregate/{p.name}")
print("\nExtended aggregate written to:", AGG)
print("Updated combined zip:", zp)
