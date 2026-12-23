"""Figure récapitulative : early exit avec le logit lens vs le tuned lens.

Une grille tâches (lignes) x modèles (colonnes). Dans chaque panneau, pour chaque
lens : « si je veux sauter au moins X % des couches, quel meilleur score je garde ? »
(meilleure config toutes stratégies confondues parmi celles qui sautent >= X %).
Score en écart à la baseline du modèle :
  - MMLU, HellaSwag, GSM8K : écart en points de % (0 = baseline, plus haut = mieux) ;
  - WikiText : perplexité / perplexité de la baseline, échelle log (1 = baseline,
    plus bas = mieux).
Dans chaque panneau, les valeurs des deux lens à 10 % de couches sautées.

Usage :
  python compare_lens.py                                  # dossiers par défaut ci-dessous
  python compare_lens.py --logit results/lmeval/<stamp> --tuned results/lmeval_tuned/<stamp>
  python compare_lens.py --out plots/compare_lens/logit_vs_tuned.png
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from bench_lmeval.metrics import higher_is_better, primary_metric

ROOT = Path(__file__).resolve().parent
RES = ROOT.parent / "final_final_final_results" / "results"
DEFAULT_LOGIT = RES / "lmeval" / "20261109_133436"
DEFAULT_TUNED = RES / "lmeval_tuned" / "20261120_192518"
DEFAULT_OUT = ROOT.parent / "final_final_final_results" / "plots" / "compare_lens" / "logit_vs_tuned.png"

TASKS = [("mmlu", "MMLU"), ("hellaswag", "HellaSwag"), ("wikitext", "WikiText"), ("gsm8k", "GSM8K")]
# coin de l'encadré des valeurs à X_MARK %, là où les courbes ne passent pas
BOX_CORNER = {"mmlu": "lower left", "hellaswag": "lower left",
              "wikitext": "lower right", "gsm8k": "upper right"}
MODELS = [("qwen3.5-2b", "Qwen3.5-2B (24 layers)"),
          ("qwen3.5-4b", "Qwen3.5-4B (32 layers)"),
          ("qwen3.5-9b", "Qwen3.5-9B (32 layers)")]
GSM8K_METRIC = "exact_match,flexible-extract"

# palette catégorielle validée (slots 1 et 2) ; textes en encres neutres
LENSES = [("logit", "logit lens", "#eb6834"), ("tuned", "tuned lens", "#2a78d6")]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

X = [i / 2 for i in range(0, 91)]          # 0 .. 45 % de couches sautées
X_MARK = 10                                # valeurs annotées
RATE_YLIM = (-45, 10)                      # points ; plus bas : coupé
PPL_YLIM = (0.8, 1000)                     # ratio de perplexité


def load(run_dir: Path, model: str, task: str):
    d = json.loads((run_dir / f"{model}_bf16" / f"{task}.json").read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if "results" in r]
    base = runs[0]["results"]
    key = GSM8K_METRIC if task == "gsm8k" and GSM8K_METRIC in base else primary_metric(task, base)
    points = [(1 - r["results"]["early_exit"]["mean_depth_ratio"], r["results"][key]) for r in runs[1:]]
    return base[key], points, key


def frontier(points, base, key):
    """Meilleure valeur relative parmi les configs qui sautent >= x, pour x dans X.
    Proportions : écart en points ; perplexité : ratio à la baseline."""
    better = max if higher_is_better(key) else min
    ys = []
    for x in X:
        cand = [s for skip, s in points if skip * 100 >= x - 1e-9]
        if not cand:
            ys.append(math.nan)
            continue
        best = better(cand)
        ys.append(100 * (best - base) if higher_is_better(key) else best / base)
    return ys


def fmt(v, rate: bool) -> str:
    if math.isnan(v):
        return "–"
    if rate:
        return f"{v:+.1f} pts"
    return f"+{100 * (v - 1):.0f}%" if v < 2 else f"×{v:,.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logit", type=Path, default=DEFAULT_LOGIT)
    ap.add_argument("--tuned", type=Path, default=DEFAULT_TUNED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--wide", action="store_true",
                    help="format 16:9 pour une diapositive : modèles en lignes, tâches en colonnes, sans titre")
    args = ap.parse_args()
    dirs = {"logit": args.logit, "tuned": args.tuned}
    wide = args.wide

    plt.rcParams.update({"font.size": 10 if wide else 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    if wide:
        fig, axes = plt.subplots(len(MODELS), len(TASKS), figsize=(16, 8.6), sharex=True)
    else:
        fig, axes = plt.subplots(len(TASKS), len(MODELS), figsize=(13, 13), sharex=True)
    fig.patch.set_facecolor("white")

    for i, (task, task_label) in enumerate(TASKS):
        for j, (model, model_label) in enumerate(MODELS):
            ax = axes[j, i] if wide else axes[i, j]
            curves, rate = {}, True
            for lens, _, _ in LENSES:
                base, points, key = load(dirs[lens], model, task)
                rate = higher_is_better(key)
                curves[lens] = frontier(points, base, key)

            # zone gagnée par le tuned lens
            lo, hi = curves["logit"], curves["tuned"]
            ax.fill_between(X, lo, hi, where=[(t > l) if rate else (t < l) for l, t in zip(lo, hi)],
                            color=LENSES[1][2], alpha=0.10, linewidth=0, interpolate=True)
            ax.axhline(0 if rate else 1, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
            for lens, label, color in LENSES:
                ax.plot(X, curves[lens], color=color, linewidth=2, label=label, solid_capstyle="round")

            # valeurs à X_MARK %
            k = X.index(X_MARK)
            ax.axvline(X_MARK, color=GRID, linewidth=1, zorder=0)
            vert, horiz = BOX_CORNER[task].split()
            ax.text(0.03 if horiz == "left" else 0.97, 0.05 if vert == "lower" else 0.95,
                    f"at {X_MARK}% skipped\nlogit: {fmt(lo[k], rate)}\ntuned: {fmt(hi[k], rate)}",
                    transform=ax.transAxes, ha=horiz, va="bottom" if vert == "lower" else "top",
                    fontsize=8, color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID))

            if rate:
                ax.set_ylim(*RATE_YLIM)
            else:
                ax.set_yscale("log")
                ax.set_ylim(*PPL_YLIM)
                ax.yaxis.set_major_locator(FixedLocator([1, 2, 10, 100, 1000]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
            ax.set_xlim(0, 45)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

            ylabel = "gap to baseline (points)" if rate else "perplexity / baseline (log)"
            if wide:
                if j == 0:
                    ax.set_title(f"{task_label}\n", fontsize=13, color=INK, fontweight="bold", pad=2)
                    ax.text(0.5, 1.03, ylabel, transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=9, color=INK_2)
                if i == 0:
                    ax.set_ylabel(model_label, fontsize=11, color=INK, fontweight="bold")
                if j == len(MODELS) - 1:
                    ax.set_xlabel("skipped layers: at least X%")
            else:
                if i == 0:
                    ax.set_title(model_label, fontsize=11, color=INK, pad=10)
                if j == 0:
                    ax.set_ylabel(f"{task_label}\n{ylabel}", fontsize=9)
                    ax.yaxis.label.set_color(INK)
                if i == len(TASKS) - 1:
                    ax.set_xlabel("skipped layers: at least X%")

    handles = [Line2D([], [], color=c, linewidth=2, label=l) for _, l, c in LENSES]
    handles.append(Line2D([], [], color=INK_2, linewidth=1, linestyle=(0, (4, 3)), label="baseline (full model)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11 if wide else 10,
               bbox_to_anchor=(0.5, 1.0 if wide else 0.955))
    if not wide:
        fig.suptitle("Early exit: logit lens vs tuned lens", fontsize=15, y=0.985, color=INK)
    fig.text(0.5, 0.012,
             "Each curve: best configuration (Entropy, StableToken, Cosine; patience 2 and 3) among those skipping "
             "at least X% of the layers.\nBlue area: gain of the tuned lens. Gaps < −45 pts and ratios > ×1000 are cut. "
             "Precision: GSM8K ±5 pts (100 problems), HellaSwag ±1.5 pts, MMLU ±0.9 pt.",
             ha="center", va="bottom", fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95) if wide else (0, 0.04, 1, 0.94))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Figure : {args.out}")


if __name__ == "__main__":
    main()
