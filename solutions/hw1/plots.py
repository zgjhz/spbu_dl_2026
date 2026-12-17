"""Rebuild report figures from the recorded CSV files, without retraining."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
import pandas as pd

OUT = Path("results")
INK = "#162C42"
COLORS = ["#718395", "#B95E15", "#285BC7", "#00816B"]
MARKS = ["o", "s", "^", "D"]
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": "#476178", "ytick.color": "#476178", "axes.edgecolor": "#D2DFE8",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titleweight": "bold", "axes.titlepad": 9, "axes.axisbelow": True,
    "lines.linewidth": 1.9, "lines.markersize": 4.5, "legend.frameon": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3EBF1",
})


def save(fig, ax, title, filename, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.937))
    fig.suptitle(title, y=0.985, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.008, 0, 0.99, 0.915), h_pad=1.6, w_pad=1.5)
    fig.savefig(OUT / filename, dpi=145, facecolor="white")
    plt.close(fig)


def curve(ax, x, y, idx, label):
    ax.plot(x, y, color=COLORS[idx], marker=MARKS[idx], label=label)


def comparison(layer_stats):
    df = pd.read_csv(OUT / ("layers.csv" if layer_stats else "sgd.csv"))
    names = ["Константа", "Нормальное", "Ксавье", "Хе"]
    fig, grid = plt.subplots(2, 4, figsize=(13.2, 6.7), sharey="row")
    for col, (act, rows) in enumerate(df.groupby("activation", sort=False)):
        top, bottom = grid[:, col]
        top.set_title(act)
        for i, (_, group) in enumerate(rows.groupby("init", sort=False)):
            if layer_stats:
                curve(top, group.layer, group.rms, i, names[i])
                curve(bottom, group.layer, group.grad_rms, i, names[i])
            else:
                curve(top, group.epoch, group.val_ce, i, names[i])
                curve(bottom, group.epoch, group.val_acc, i, names[i])
        if layer_stats:
            for ax in (top, bottom):
                ax.set_yscale("log")
                ax.set_xticks(range(1, 10))
            top.set_yticks([0.001, 0.01, 0.1, 1, 10])
            bottom.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
            bottom.set_xlabel("Номер слоя")
        else:
            for ax in (top, bottom):
                ax.set_xticks(sorted(df.epoch.unique()))
            bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            bottom.set_xlabel("Эпоха")
    if layer_stats:
        grid[0, 0].set_ylabel("RMS выхода")
        grid[1, 0].set_ylabel("RMS градиента")
        save(fig, grid[0, 0], "Масштаб сигнала до обучения", "layers.png")
    else:
        grid[0, 0].set_ylabel("Кросс-энтропия")
        grid[1, 0].set_ylabel("Точность")
        save(fig, grid[0, 0], "SGD на FashionMNIST  ·  валидация", "sgd.png")



def distributions():
    df = pd.read_csv(OUT / "distributions.csv")
    labels = ["Константа", "Нормальное", "Ксавье", "Хе"]
    for field, title in [("output", "Модули выходов"), ("gradient", "Модули градиентов")]:
        fig, grid = plt.subplots(4, 4, figsize=(12.5, 9.5), sharex=True, sharey=True)
        for i, (act, block) in enumerate(df[df.field == field].groupby("activation", sort=False)):
            grid[i, 0].set_ylabel(act, labelpad=10, fontweight="bold")
            for j, (_, series) in enumerate(block.groupby("init", sort=False)):
                ax = grid[i, j]
                counts = series.loc[:, "zero":].to_numpy().T
                # Common power scale makes low-frequency tails visible.
                im = ax.imshow(counts / counts.sum(0), origin="lower", aspect="auto",
                               cmap="Blues", norm=PowerNorm(0.45, vmin=0, vmax=1))
                ax.grid(False)
                ax.set_xticks(range(9), range(1, 10))
                ax.set_yticks([0, 2, 6, 10, 14, 18],
                              ["ноль", "−16", "−12", "−8", "−4", "0"])
                ax.axhline(0.5, color="#97ACC0", lw=0.6)
                if i == 0:
                    ax.set_title(labels[j])
        fig.suptitle(title + " по слоям", fontsize=16, y=0.98, fontweight="bold")
        fig.text(0.5, 0.929, "По горизонтали — слой, по вертикали — порядок величины (10ⁿ)",
                 ha="center", fontsize=11)
        fig.subplots_adjust(left=0.09, right=0.90, bottom=0.055, top=0.865,
                            hspace=0.12, wspace=0.09)
        colorbar = fig.colorbar(im, cax=fig.add_axes([0.917, 0.24, 0.013, 0.48]),
                                ticks=[0, .01, .05, .2, .5, 1], format=PercentFormatter(1))
        colorbar.ax.set_title("Доля", fontsize=10)
        fig.savefig(OUT / f"{field}_distribution.png", dpi=135, facecolor="white")
        plt.close(fig)


def optimizers():
    df = pd.read_csv(OUT / "optimizers.csv")
    weights = pd.read_csv(OUT / "weights.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1))
    metrics = [("train_ce", "Ошибка обучения"), ("val_ce", "Ошибка валидации"),
               ("grad_norm", "Средняя норма градиента"), ("val_acc", "Точность валидации")]
    for ax, (metric, title) in zip(axes.flat, metrics):
        for i, (opt, group) in enumerate(df.groupby("optimizer", sort=False)):
            curve(ax, group.epoch, group[metric], i, opt)
        ax.set_title(title, loc="left")
        ax.set_xticks(sorted(df.epoch.unique()))
        ax.set_xlabel("Эпоха")
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    save(fig, axes[0, 0], "Сравнение оптимизаторов  ·  FashionMNIST", "optimizers.png")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharey=True)
    for ax, (name, group) in zip(axes.flat, weights.groupby("optimizer", sort=False)):
        for i, (epoch, w) in enumerate(group.groupby("epoch")):
            freq = (w["count"] / w.total).where(w["count"] > 0)
            ax.stairs(freq, [*w.left, w.right.iloc[-1]], baseline=None,
                      label=f"Эпоха {epoch}" if epoch else "До обучения",
                      color=COLORS[i], linewidth=1.6, linestyle=["--", ":", "-"][i])
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("Значение веса")
        ax.set_xlim(-0.49, 0.49)
    for ax in axes[:, 0]:
        ax.set_ylabel("Доля в интервале")
    save(fig, axes[0, 0], "Распределения весов  ·  все линейные слои", "weights.png", 3)


def songs():
    df = pd.read_csv(OUT / "songs_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, (key, title) in zip(axes, [("train_mse", "Обучение"), ("val_mse", "Валидация")]):
        for i, name in enumerate(["SGD", "torch.AdamW", "AdamW"]):
            s = df[df.method == name]
            ax.plot(s.epoch, s[key], label=["SGD с импульсом", "PyTorch AdamW", "Свой AdamW"][i],
                    color=COLORS[[1, 2, 3][i]], lw=[1.6, 2.8, 2][i], ls=["-", "-", "--"][i])
        ax.set_title(title, loc="left")
        ax.set_ylabel("MSE, годы²")
        ax.set_xlabel("Эпоха")
    custom = df[df.method == "AdamW"]
    best = custom.loc[custom.val_mse.idxmin()]
    axes[1].scatter(best.epoch, best.val_mse, color=INK, s=35, zorder=5)
    axes[1].annotate(f"{best.val_mse:.2f}", (best.epoch, best.val_mse), xytext=(12, 11),
                     textcoords="offset points", fontweight="bold")
    save(fig, axes[0], "Предсказание года выпуска песни", "songs.png", 3)


if __name__ == "__main__":
    comparison(True)
    comparison(False)
    distributions()
    optimizers()
    if (OUT / "songs_curves.csv").exists():
        songs()
