"""Plot benchmark results for lab4 (raport.tex)."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOOLS_DIR = Path(__file__).resolve().parent
LAB_DIR = TOOLS_DIR.parent
ROOT_DIR = LAB_DIR.parent
CSV_PATH = LAB_DIR / "benchmark_results.csv"
OUT_DIR = ROOT_DIR / "png"


def fit_power_law(n: np.ndarray, t: np.ndarray):
    # ln t = ln alpha + beta ln N
    beta, ln_alpha = np.polyfit(np.log(n), np.log(t), 1)
    alpha = float(np.exp(ln_alpha))
    return alpha, float(beta)


def main() -> None:
    data = np.genfromtxt(CSV_PATH, delimiter=",", names=True,
                         case_sensitive=True)
    ks = data["k"].astype(int)
    n = data["N"].astype(float)
    t = data["matvec_time_ms"].astype(float)
    alpha, beta = fit_power_law(n, t)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ticks = n
    tick_labels = [f"$2^{{{3 * k}}}={int(v)}$" for k, v in zip(ks, n)]

    plt.rcParams.update({"font.size": 11, "figure.dpi": 160})

    # Figure 1: measured time
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(n, t, "o-", color="#1f4e79", linewidth=1.8, markersize=7,
              markerfacecolor="#d95f02", markeredgecolor="#1f4e79",
              label="pomiar (mediana)")
    for x, y in zip(n, t):
        ax.annotate(f"{y:.6g} ms", (x, y), textcoords="offset points",
                    xytext=(8, 8), fontsize=9)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Rozmiar macierzy $N = 2^{3k}$")
    ax.set_ylabel("Czas mnożenia przez wektor [ms]")
    ax.set_title("Mnożenie macierzy skompresowanej przez wektor")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "matvec_time.png")
    plt.close(fig)

    # Figure 2: fit alpha * N^beta
    n_fit = np.geomspace(n.min(), n.max(), 200)
    t_fit = alpha * n_fit ** beta

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(n, t, "o", color="#d95f02", markersize=8,
              markeredgecolor="#1f4e79", label="pomiar")
    ax.loglog(n_fit, t_fit, "-", color="#1f4e79", linewidth=1.8,
              label=rf"dopasowanie $\alpha N^{{\beta}}$"
                    rf" ($\alpha={alpha:.3g}$, $\beta={beta:.3f}$)")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Rozmiar macierzy $N = 2^{3k}$")
    ax.set_ylabel("Czas mnożenia przez wektor [ms]")
    ax.set_title("Dopasowanie $\\alpha N^{\\beta}$ (skala logarytmiczna)")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "matvec_fit.png")
    plt.close(fig)

    # save fitted values for the report
    print(f"alpha={alpha:.10g} beta={beta:.10g}")
    for k, nn, tt in zip(ks, n, t):
        print(f"k={k} N={int(nn)} t_ms={tt:.10g} t_fit_ms={alpha * nn ** beta:.10g}")


if __name__ == "__main__":
    main()
