from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def save_plot(fig, filename, directory="plots"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_learning_curves(history, directory="plots"):
    track_metrics = [key for key in history if key.startswith("val_") and key.endswith("_mae")]
    fig, axes = plt.subplots(1, 2 if track_metrics else 1, squeeze=False,
                             figsize=(11 if track_metrics else 7, 4), layout="constrained")
    loss_ax = axes[0, 0]
    epochs = range(1, len(history["loss"]) + 1)
    for key, label in [("loss", "Augmented training"), ("clean_train_mse", "Clean training sample"),
                       ("val_loss", "Validation")]:
        if key in history:
            loss_ax.plot(epochs, history[key], marker=".", label=label)
    loss_ax.set(title="Steering loss", ylabel="Mean squared error")
    if track_metrics:
        track_ax = axes[0, 1]
        for key in track_metrics:
            track_ax.plot(epochs, history[key], marker=".", label=key[4:-4].replace("_", " ").title())
        track_ax.set(title="Held-out drives", ylabel="Mean absolute steering error")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    save_plot(fig, "learning_curves.png", directory)
