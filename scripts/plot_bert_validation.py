"""Plot the epoch metrics exported by the Level-2 Colab notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
epochs = pd.read_csv(root / "results_43" / "bert_validation_epochs.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
for learning_rate, trials in epochs.groupby("learning_rate"):
    trials = trials.sort_values("epoch")
    for ax, metric in zip(axes, ["val_accuracy", "val_macro_f1"]):
        ax.plot(trials["epoch"], trials[metric], marker="o", label=f"LR {learning_rate:g}")
for ax, measure in zip(axes, ["Validation accuracy", "Validation macro-F1"]):
    ax.set(xlabel="Epoch", ylabel=measure, xticks=sorted(epochs["epoch"].unique()))
    ax.legend()
fig.tight_layout()
fig.savefig(root / "figures" / "bert_validation_curves.png", dpi=180)
