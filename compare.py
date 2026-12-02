"""Compare Vanilla and Hierarchical TM runs: accuracy, clause statistics, and figures.

    .venv\\Scripts\\python.exe compare.py            (reads results/, writes results/comparison/)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("vanilla", "hierarchical")
LABEL = {"vanilla": "Vanilla TM", "hierarchical": "Hierarchical TM"}
COLOR = {"vanilla": "#257de0", "hierarchical": "#f47230"}   # categorical slots 1 and 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = ("accuracy", "precision", "recall", "specificity", "f1")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160,
})


def load_runs(root: Path) -> dict[str, list[dict]]:
    runs = {m: [] for m in MODELS}
    for model in MODELS:
        for seed_dir in sorted((root / model).glob("seed*")):
            final = seed_dir / "final_metrics.json"
            if not final.exists():
                continue
            run = json.loads(final.read_text(encoding="utf-8"))
            if "interpretability" not in run:
                print(f"Skipping {seed_dir}: clause extraction is not finished (run clauses.py)")
                continue
            with (seed_dir / "epoch_metrics.csv").open(encoding="utf-8") as f:
                run["history"] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
            run["stats"] = dict(np.load(seed_dir / "clause_stats.npz"))
            with (seed_dir / "word_importance.csv").open(encoding="utf-8") as f:
                run["words"] = list(csv.DictReader(f))
            run["dir"] = seed_dir
            runs[model].append(run)
    return runs


def check_comparable(runs) -> None:
    """Stop unless all runs used the same data and the same settings (only the model may differ)."""
    all_runs = [run for model in MODELS for run in runs[model]]
    reference = all_runs[0]
    for run in all_runs[1:]:
        if run["dataset"]["fingerprint"] != reference["dataset"]["fingerprint"]:
            raise SystemExit(f"{run['dir']} and {reference['dir']} used different documents or pairs")
        different = [k for k in reference["config"] if k != "model" and run["config"].get(k) != reference["config"][k]]
        if different:
            raise SystemExit(f"{run['dir']} and {reference['dir']} have different settings: {different}")
    seeds = {model: [run["seed"] for run in runs[model]] for model in MODELS}
    if seeds["vanilla"] != seeds["hierarchical"]:
        print(f"WARNING: the models do not have the same finished seeds: {seeds}")


def mean_std(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


# ---------------------------------------------------------------- tables
def summary_table(runs) -> list[dict]:
    rows = []
    for model in MODELS:
        for run in runs[model]:
            interp = run["interpretability"]
            rows.append({
                "model": model, "seed": run["seed"], "best_epoch": run["best_validation_epoch"],
                "validation_accuracy": run["best_validation_accuracy"],
                **{f"test_{m}": run["test"][m] for m in METRICS},
                "test_accuracy_threshold0": run["test_threshold0"]["accuracy"],
                "train_accuracy": run["train"]["accuracy"],
                "last10_mean_validation_accuracy": run["last10_mean_validation_accuracy"],
                "active_clauses": interp["active_clauses"],
                "constant_clauses": interp["constant_clauses"],
                "inactive_clauses": interp["inactive_clauses"],
                "impossible_clauses": interp["impossible_clauses"],
                "mean_literals_active": interp["mean_effective_positive_literals_active"]
                + interp["mean_effective_negated_literals_active"],
                "mean_positive_literals_active": interp["mean_effective_positive_literals_active"],
                "mean_negated_literals_active": interp["mean_effective_negated_literals_active"],
                "median_literals_active": interp["median_effective_literals_active"],
                "discriminative_clauses": interp["discriminative_clauses"],
                "discrimination_share_top50": interp["discrimination_share_top50"],
                "supporting_clauses_per_prediction": interp["mean_supporting_clauses_per_prediction"],
                "literals_per_explanation": interp["mean_literals_in_supporting_clauses"],
                "train_epoch_seconds": run["runtime"]["mean_train_epoch_s"],
            })
    return rows


def aggregate(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("model", "seed")]
    result = {}
    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        if model_rows:
            result[model] = {k: dict(zip(("mean", "std"), mean_std([r[k] for r in model_rows]))) for k in keys}
            result[model]["seeds"] = [r["seed"] for r in model_rows]
    return result


def markdown_table(agg: dict) -> str:
    def fmt(model, key, pct=True, digits=1):
        if model not in agg:
            return "-"
        m, s = agg[model][key]["mean"], agg[model][key]["std"]
        return f"{100 * m:.{digits}f} ± {100 * s:.{digits}f}" if pct else f"{m:.{digits}f} ± {s:.{digits}f}"

    lines = ["| Metric | Vanilla TM | Hierarchical TM |", "|---|---|---|"]
    for key, name in (("test_accuracy", "Test accuracy (%)"), ("test_precision", "Test precision (%)"),
                      ("test_recall", "Test recall / same-pair accuracy (%)"),
                      ("test_specificity", "Test specificity / different-pair accuracy (%)"),
                      ("test_f1", "Test F1 (%)"), ("test_accuracy_threshold0", "Test accuracy, threshold 0 (%)"),
                      ("validation_accuracy", "Validation accuracy (%)"),
                      ("train_accuracy", "Training accuracy (%)"),
                      ("last10_mean_validation_accuracy", "Mean validation accuracy, last 10 epochs (%)")):
        lines.append(f"| {name} | {fmt('vanilla', key)} | {fmt('hierarchical', key)} |")
    for key, name, digits in (("best_epoch", "Best validation epoch", 1),
                              ("active_clauses", "Active clauses", 1),
                              ("constant_clauses", "Constant (always-true) clauses", 1),
                              ("inactive_clauses", "Inactive clauses (never true in train/validation)", 1),
                              ("impossible_clauses", "Logically impossible clauses", 1),
                              ("mean_positive_literals_active", "Effective positive literals / active clause", 1),
                              ("mean_negated_literals_active", "Effective negated literals / active clause", 1),
                              ("median_literals_active", "Median effective literals / active clause", 1),
                              ("discriminative_clauses", "Discriminative clauses (disc. > 0.05)", 1),
                              ("discrimination_share_top50", "Share of discrimination in top 50 clauses", 2),
                              ("supporting_clauses_per_prediction", "Supporting clauses per prediction", 1),
                              ("literals_per_explanation", "Literals in a prediction's supporting clauses", 0),
                              ("train_epoch_seconds", "Training time per epoch (s)", 1)):
        lines.append(f"| {name} | {fmt('vanilla', key, False, digits)} | {fmt('hierarchical', key, False, digits)} |")
    return "\n".join(lines)


def mcnemar_tests(runs) -> list[dict]:
    """Exact McNemar test per seed on the shared test pairs (both models see identical pairs)."""
    from scipy.stats import binomtest
    results = []
    by_seed = {m: {r["seed"]: r for r in runs[m]} for m in MODELS}
    for seed in sorted(set(by_seed["vanilla"]) & set(by_seed["hierarchical"])):
        correct = {}
        for model in MODELS:
            data = np.load(by_seed[model][seed]["dir"] / "test_predictions.npz")
            correct[model] = (data["scores"] >= data["threshold"]) == (data["targets"] == 1)
        only_vanilla = int((correct["vanilla"] & ~correct["hierarchical"]).sum())
        only_hierarchical = int((~correct["vanilla"] & correct["hierarchical"]).sum())
        n = only_vanilla + only_hierarchical
        p = binomtest(only_vanilla, n, 0.5).pvalue if n else 1.0
        results.append({"seed": seed, "only_vanilla_correct": only_vanilla,
                        "only_hierarchical_correct": only_hierarchical, "p_value": float(p)})
    return results


# ---------------------------------------------------------------- figures
def fig_learning_curves(runs, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, key, title in zip(axes, ("train_accuracy", "validation_accuracy"),
                              ("Training pairs (sample)", "Validation pairs")):
        for model in MODELS:
            if not runs[model]:
                continue
            curves = np.array([[row[key] for row in run["history"]] for run in runs[model]]) * 100
            epochs = np.arange(1, curves.shape[1] + 1)
            mean = curves.mean(axis=0)
            ax.plot(epochs, mean, color=COLOR[model], lw=2, label=LABEL[model])
            if len(curves) > 1:
                ax.fill_between(epochs, curves.min(axis=0), curves.max(axis=0), color=COLOR[model], alpha=0.15, lw=0)
            ax.annotate(f"{mean[-1]:.1f}", (epochs[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.axhline(50, color=TEXT2, lw=1, ls=":")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Accuracy per epoch (line: mean over seeds, band: min-max)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)


def fig_metric_comparison(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = ("Accuracy", "Precision", "Recall\n(same pairs)", "Specificity\n(different pairs)", "F1")
    for i, model in enumerate(MODELS):
        offset = -0.17 if i == 0 else 0.17
        for j, metric in enumerate(METRICS):
            values = np.array([run["test"][metric] for run in runs[model]]) * 100
            if not len(values):
                continue
            ax.bar(j + offset, values.mean(), width=0.32, color=COLOR[model], edgecolor="white", linewidth=2,
                   label=LABEL[model] if j == 0 else None)
            ax.scatter(np.full(len(values), j + offset), values, color=TEXT, s=12, zorder=3,
                       label="Individual seed" if (i == 1 and j == 0) else None)
            ax.text(j + offset, values.max() + 1.2, f"{values.mean():.1f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(METRICS)), names)
    ax.set_ylim(0, 100)
    ax.axhline(50, color=TEXT2, lw=1, ls=":")
    ax.set_ylabel("Test score (%)")
    ax.set_title("Test metrics at the best validation epoch", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "test_metrics.png")
    plt.close(fig)


def fig_clause_status(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    parts = (("active", "Active", "#257de0"), ("constant", "Constant (always true)", "#00b894"),
             ("inactive", "Inactive (never true in train/val)", "#999999"),
             ("impossible", "Impossible", "#191919"))
    for row, model in enumerate(MODELS):
        if not runs[model]:
            continue
        stats = runs[model][0]["stats"]
        counts = {key: int(stats[key].sum()) for key, _, _ in parts}
        left = 0
        for key, name, color in parts:
            ax.barh(row, counts[key], left=left, color=color, edgecolor="white", linewidth=2,
                    label=name if row == 0 else None)
            if counts[key] > 40:
                ax.text(left + counts[key] / 2, row, str(counts[key]), ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold")
            left += counts[key]
    ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
    ax.set_xlabel("Clauses (seed 1)")
    ax.set_title("Clause status after training", loc="left", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=9, columnspacing=1.2)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "clause_status.png")
    plt.close(fig)


def fig_clause_size(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for model in MODELS:
        if not runs[model]:
            continue
        stats = runs[model][0]["stats"]
        size = (stats["effective_positive"] + stats["effective_negated"])[stats["active"]]
        size = np.sort(size)
        ax.step(size, np.arange(1, len(size) + 1) / len(size) * 100, where="post", color=COLOR[model], lw=2,
                label=f"{LABEL[model]} (median {np.median(size):.0f})")
    ax.set_xscale("log")
    ax.set_xlabel("Effective literals in clause (log scale)")
    ax.set_ylabel("Active clauses with at most this many (%)")
    ax.set_title("Clause length: how many literals must a reader check?", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "clause_length.png")
    plt.close(fig)


def fig_discrimination(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for model in MODELS:
        if not runs[model]:
            continue
        d = np.sort(runs[model][0]["stats"]["discrimination"])[::-1]
        ax.plot(np.arange(1, len(d) + 1), d, color=COLOR[model], lw=2, label=LABEL[model])
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Clause rank (log scale)")
    ax.set_ylabel("Discrimination")
    ax.set_title("Clause discrimination = polarity × (fire rate on same − fire rate on different pairs)",
                 loc="left", fontsize=10)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "clause_discrimination.png")
    plt.close(fig)


def fig_top_words(runs, out: Path, n: int = 12) -> None:
    """Per model: the literals carrying most evidence for 'same' and for 'different'."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, model in enumerate(MODELS):
        if not runs[model]:
            continue
        words = runs[model][0]["words"]
        for col, (sign, title) in enumerate(((1, "evidence for 'same category'"), (-1, "evidence for 'different category'"))):
            ax = axes[row, col]
            chosen = [r for r in words if np.sign(float(r["signed_importance"])) == sign]
            chosen = sorted(chosen, key=lambda r: -float(r["importance"]))[:n]
            labels = [("NOT " if r["literal"] == "negated" else "") + f"{r['block']}:{r['word']}" for r in chosen]
            y = np.arange(len(chosen))
            ax.barh(y, [float(r["importance"]) for r in chosen], color=COLOR[model], edgecolor="white", linewidth=1.5)
            ax.set_yticks(y, labels)
            ax.invert_yaxis()
            ax.set_title(f"{LABEL[model]}: {title}", loc="left")
            ax.grid(axis="y", visible=False)
            if row == 1:
                ax.set_xlabel("Summed discrimination of the clauses that include the literal")
    fig.suptitle(f"Top {n} literals per vote direction (seed 1)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "top_literals.png")
    plt.close(fig)


def fig_literals_by_block(runs, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, kind in zip(axes, ("positive", "negated")):
        blocks = None
        for i, model in enumerate(MODELS):
            if not runs[model]:
                continue
            by_block = runs[model][0]["interpretability"]["effective_literals_by_block"]
            blocks = list(by_block)
            values = [by_block[b][kind] for b in blocks]
            x = np.arange(len(blocks)) + (-0.2 if i == 0 else 0.2)
            ax.bar(x, values, width=0.38, color=COLOR[model], edgecolor="white", linewidth=2, label=LABEL[model])
            for xi, v in zip(x, values):
                ax.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
        if blocks:
            ax.set_xticks(range(len(blocks)), [f"{b} block" for b in blocks])
        ax.set_title(f"Effective {kind} literals", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Literals summed over clauses (seed 1)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "literals_by_block.png")
    plt.close(fig)


def fig_clause_diagrams(runs, out: Path) -> None:
    """One diagram per clause: the two strongest clauses per vote direction and model (first seed)."""
    out.mkdir(exist_ok=True)
    for model in MODELS:
        if not runs[model]:
            continue
        run = runs[model][0]
        for d in json.loads((run["dir"] / "clause_diagrams.json").read_text(encoding="utf-8")):
            rows = [max(1, len(g["alternatives"])) for g in d["groups"]]
            total = sum(rows)
            fig, ax = plt.subplots(figsize=(12, 1.0 + 0.8 * total))
            ax.axis("off")
            ax.set_xlim(0, 12)
            ax.set_ylim(total, 0)

            def box(x, y, text, color, **kwargs):
                ax.text(x, y, text, va="center", fontsize=9, color=TEXT,
                        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=color, linewidth=1.5), **kwargs)

            def line(x0, y0, x1, y1):
                ax.plot([x0, x1], [y0, y1], color="#b5b5b5", lw=1.2, zorder=0)

            top = 0
            for group, n in zip(d["groups"], rows):
                middle = top + n / 2
                line(1.0, total / 2, 3.0, middle)
                joined = "\nOR" if len(group["alternatives"]) > 1 else ""
                if group["alternatives"] and group["never_true_alternatives"]:
                    joined += f"\n(+{group['never_true_alternatives']} never true)"
                box(3.0, middle, f"{group['block']} block{joined}", TEXT2, ha="center")
                if not group["alternatives"]:
                    line(3.0, middle, 4.6, middle)
                    box(4.6, middle, "always TRUE", TEXT2, ha="left")
                for i, a in enumerate(group["alternatives"]):
                    y = top + i + 0.5
                    line(3.0, middle, 4.6, y)
                    words = ", ".join(("NOT " if w["negated"] else "") + f"{w['word']} ({100 * w['violated_by']:.0f}%)"
                                      for w in a["most_decisive"])
                    text = f"{a['required']} required and {a['forbidden']} forbidden words"
                    box(4.6, y, text + (f"\n{words}" if words else " (always TRUE)"), COLOR[model], ha="left")
                top += n
            box(1.0, total / 2, f"Clause {d['clause']}\nAND", COLOR[model], ha="center")
            fig.suptitle(f"{LABEL[model]}, seed {run['seed']}: clause {d['clause']} votes '{d['votes_for']} category'. "
                         f"True for {100 * d['fire_rate_same']:.1f}% of same and "
                         f"{100 * d['fire_rate_different']:.1f}% of different validation pairs",
                         fontsize=10.5, fontweight="bold", x=0.02, ha="left")
            fig.text(0.02, 0.02, "Words shown: those that most often make the conjunction false "
                     "(share of validation pairs that violate the literal).", fontsize=8.5, color=TEXT2)
            fig.subplots_adjust(left=0.02, right=0.99, top=1 - 0.45 / fig.get_figheight(), bottom=0.35 / fig.get_figheight())
            fig.savefig(out / f"{model}_{d['votes_for']}_{d['rank']}.png")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results / "comparison"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.results)
    if not any(runs.values()):
        raise SystemExit(f"No finished runs found in {args.results}")
    check_comparable(runs)
    for model in MODELS:
        print(f"{model}: seeds {[r['seed'] for r in runs[model]]}")

    rows = summary_table(runs)
    with (out / "summary_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    agg = aggregate(rows)
    table = markdown_table(agg)
    tests = mcnemar_tests(runs)
    agg["mcnemar"] = tests
    (out / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    if tests:
        table += "\n\nExact McNemar test on the shared test pairs (calibrated threshold):\n\n"
        table += "| Seed | Only Vanilla correct | Only Hierarchical correct | p-value |\n|---|---|---|---|\n"
        table += "\n".join(f"| {t['seed']} | {t['only_vanilla_correct']} | {t['only_hierarchical_correct']} | "
                           f"{t['p_value']:.2g} |" for t in tests)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    fig_learning_curves(runs, figures)
    fig_metric_comparison(runs, figures)
    fig_clause_status(runs, figures)
    fig_clause_size(runs, figures)
    fig_discrimination(runs, figures)
    fig_top_words(runs, figures)
    fig_literals_by_block(runs, figures)
    fig_clause_diagrams(runs, figures / "clauses")
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
