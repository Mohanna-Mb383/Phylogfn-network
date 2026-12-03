import csv
import pickle
import ast
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

home = Path.home()
repo = home / "ds1_knn_paired_300"

baseline_file = repo / "results/DS1/paper_methods/ds1_tb_metrics.csv"

knn_file = (
    home / "knn_fix_runs"
    / "ds1_knn_free_gpu_20261123_093107"
    / "20261123_093129_ds1_knn_300"
    / "history.pkl"
)

output = (
    repo / "results/network/DS1"
    / "knn_k5_vectorized_20261123"
    / "comparison/figures"
)
output.mkdir(parents=True, exist_ok=True)

with baseline_file.open() as f:
    baseline = list(csv.DictReader(f))

with knn_file.open("rb") as f:
    knn = pickle.load(f)

assert [int(r["epoch"]) for r in baseline] == list(range(300))
assert [int(r["epoch"]) for r in knn] == list(range(300))
assert abs(float(baseline[-1]["mll"]) + 7043.032) < 2
assert abs(float(knn[-1]["mll"]) + 7154.572) < 1
assert list(knn[-1]["hist_R"]) == [831, 183, 10]

def values(rows, names):
    result = []
    for row in rows:
        normalized = {
            "".join(c for c in k.lower() if c.isalnum()): v
            for k, v in row.items()
        }
        value = None
        for name in names:
            key = "".join(c for c in name.lower() if c.isalnum())
            if key in normalized:
                value = normalized[key]
                break
        if value is None:
            return None
        try:
            result.append(float(value))
        except (ValueError, TypeError):
            return None
    return np.array(result)

metrics = {
    "mll": (["mll"], "Marginal log-likelihood"),
    "pearson": (["pearsonr", "pearson_r"], "Pearson correlation"),
    "mean_r": (["mean_R", "mean_r"], "Mean reticulation count"),
    "tb_loss": (["loss_mean", "tb_loss"], "TB loss"),
    "log_z": (["log_Z", "logZ"], "Learned log Z"),
    "sampled_score": (
        ["sampled_log_score_mean"], "Mean sampled log score"
    ),
    "rejected_updates": (
        ["n_updates_rejected"], "Rejected optimizer updates"
    )
}

for name, (aliases, title) in metrics.items():
    a = values(baseline, aliases)
    b = values(knn, aliases)

    if a is None or b is None:
        print("SKIPPED, missing metric:", name)
        continue

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(range(300), a, label="Without KNN")
    ax.plot(range(300), b, label="With KNN, k=5")
    ax.set_title("DS1 - " + title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xlim(0, 299)
    if name == "tb_loss":
        ax.set_yscale("symlog", linthresh=1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    filename = f"compare_{name}_epochs_0_299.png"
    fig.savefig(output / filename, dpi=200)
    plt.close(fig)
    print("CREATED:", filename)

def get_hist(row):
    h = row.get("hist_R")
    if h is None:
        return None
    if isinstance(h, str):
        h = ast.literal_eval(h)
    return np.array(h, dtype=float)

A = [get_hist(r) for r in baseline]
B = [get_hist(r) for r in knn]

if all(h is not None for h in A + B):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    for ax, data, label in zip(
        axes, [A, B], ["Without KNN", "With KNN, k=5"]
    ):
        counts = np.array(data)
        fractions = counts / counts.sum(axis=1, keepdims=True)
        ax.stackplot(
            range(300), fractions.T,
            labels=["R=0", "R=1", "R=2"]
        )
        ax.set_title(label)
        ax.set_ylabel("Fraction of networks")
        ax.set_ylim(0, 1)

    axes[0].legend()
    axes[1].set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(
        output / "compare_reticulation_distribution_epochs_0_299.png",
        dpi=200
    )
    plt.close(fig)
    print("CREATED: reticulation distribution")
else:
    print("SKIPPED: reticulation histogram missing from baseline")

print("DONE. Figures saved in:", output)
