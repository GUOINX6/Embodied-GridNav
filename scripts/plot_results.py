"""Plot benchmark metrics saved by evaluate.py."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def load_metrics() -> pd.DataFrame:
    """Load metrics_by_difficulty.csv when available, otherwise metrics.csv."""

    by_difficulty = RESULTS_DIR / "metrics_by_difficulty.csv"
    metrics = RESULTS_DIR / "metrics.csv"
    if by_difficulty.exists():
        return pd.read_csv(by_difficulty)
    if metrics.exists():
        df = pd.read_csv(metrics)
        if "difficulty" not in df.columns:
            df.insert(0, "difficulty", "medium")
        return df
    raise FileNotFoundError("No metrics file found. Run evaluate.py before plotting results.")


def bar_metric(df: pd.DataFrame, metric: str, title: str, ylabel: str, save_path: Path) -> None:
    """Plot a grouped bar chart for a metric."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    pivot = df.pivot_table(index="agent", columns="difficulty", values=metric, aggfunc="mean")
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), rot=0)
    ax.set_title(title)
    ax.set_xlabel("Agent")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Difficulty")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def difficulty_plot(df: pd.DataFrame, save_path: Path) -> None:
    """Plot success rate across difficulty levels for each agent."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    pivot = df.pivot_table(index="difficulty", columns="agent", values="success_rate", aggfunc="mean")
    order = [name for name in ["easy", "medium", "hard"] if name in pivot.index]
    if order:
        pivot = pivot.loc[order]
    ax = pivot.plot(kind="line", marker="o", figsize=(8, 4.5))
    ax.set_title("Success Rate Across Difficulty Levels")
    ax.set_xlabel("Difficulty")
    ax.set_ylabel("Success Rate")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Agent")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def main() -> None:
    try:
        df = load_metrics()
    except FileNotFoundError as exc:
        print(str(exc))
        sys.exit(1)

    required = {"agent", "difficulty", "success_rate", "spl", "avg_path_length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metrics file is missing columns: {sorted(missing)}")

    bar_metric(
        df,
        "success_rate",
        "Success Rate Comparison",
        "Success Rate",
        RESULTS_DIR / "success_rate_comparison.png",
    )
    bar_metric(df, "spl", "SPL Comparison", "SPL", RESULTS_DIR / "spl_comparison.png")
    bar_metric(
        df,
        "avg_path_length",
        "Average Path Length Comparison",
        "Average Path Length",
        RESULTS_DIR / "path_length_comparison.png",
    )
    difficulty_plot(df, RESULTS_DIR / "difficulty_comparison.png")

    print(f"Saved plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
