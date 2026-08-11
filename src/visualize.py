#!/usr/bin/env python3
"""Generate the canonical SCORE benchmark charts from `results/chart_data.json`.

Produces five publication-ready PNGs in `results/figures/`:
    1. fig1_model_performance.png    - bar chart of overall EM per model
    2. fig2_model_tier_heatmap.png   - model x tier heatmap (EM %)
    3. fig3_style_comparison.png     - average EM by dialogue style
    4. fig4_tier_comparison.png      - average EM by tier
    5. fig5_model_style_heatmap.png  - model x style heatmap (EM %)

Usage:
    python src/visualize.py
    python src/visualize.py --data results/chart_data.json --out results/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "results" / "chart_data.json"
DEFAULT_OUT = REPO_ROOT / "results" / "figures"


def load_chart_data(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def fig1_model_performance(data, out_dir):
    models = data["models"]
    em = [v * 100 if v <= 1.0 else v for v in data["exact_match"]]
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.RdYlGn(np.array(em) / 100)
    bars = ax.barh(models, em, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Exact Match Accuracy (%)", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 100)
    for bar, val in zip(bars, em):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", fontsize=10)
    plt.tight_layout()
    out_path = out_dir / "fig1_model_performance.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def fig2_model_tier_heatmap(data, out_dir):
    models = data["models"]
    tiers = data["tiers"]
    heatmap = np.array(data["tier_heatmap"]) * 100
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(heatmap, cmap="RdYlGn", aspect="auto", vmin=40, vmax=90)
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(tiers, fontsize=11)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlabel("Task Tier", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)
    ax.set_title("Model Performance by Task Tier (%)", fontsize=14, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy (%)", fontsize=11)
    for i in range(len(models)):
        for j in range(len(tiers)):
            color = "white" if heatmap[i, j] < 60 else "black"
            ax.text(j, i, f"{heatmap[i, j]:.0f}", ha="center", va="center",
                    fontsize=9, color=color)
    plt.tight_layout()
    out_path = out_dir / "fig2_model_tier_heatmap.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def fig3_style_comparison(data, out_dir):
    styles = data["styles"]
    values = [v * 100 if v <= 1.0 else v for v in data["style_performance"]]
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(styles, values, color=colors, edgecolor="black", linewidth=1, width=0.6)
    ax.set_ylabel("Exact Match Accuracy (%)", fontsize=12)
    ax.set_xlabel("Dialogue Style", fontsize=12)
    ax.set_title("Performance by Dialogue Style", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%",
                ha="center", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "fig3_style_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def fig4_tier_comparison(data, out_dir):
    tiers = data["tiers"]
    values = [v * 100 if v <= 1.0 else v for v in data["tier_performance"]]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]
    tier_labels = ["Basic\nUnderstanding", "Commonsense\nReasoning",
                   "Scenario\nComprehension", "Counterfactual\nReasoning"]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(tiers, values, color=colors, edgecolor="black", linewidth=1, width=0.6)
    ax.set_ylabel("Exact Match Accuracy (%)", fontsize=12)
    ax.set_xlabel("Task Tier", fontsize=12)
    ax.set_title("Performance by Task Tier", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%",
                ha="center", fontsize=12, fontweight="bold")
    ax.set_xticklabels([f"{t}\n({tier_labels[i]})" for i, t in enumerate(tiers)], fontsize=10)
    plt.tight_layout()
    out_path = out_dir / "fig4_tier_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def fig5_model_style_heatmap(data, out_dir):
    models = data["models"]
    styles = data["styles"]
    heatmap = np.array(data["style_heatmap"]) * 100
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(heatmap, cmap="RdYlGn", aspect="auto", vmin=45, vmax=85)
    ax.set_xticks(range(len(styles)))
    ax.set_xticklabels(styles, fontsize=11)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlabel("Dialogue Style", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)
    ax.set_title("Model Performance by Dialogue Style (%)", fontsize=14, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy (%)", fontsize=11)
    for i in range(len(models)):
        for j in range(len(styles)):
            color = "white" if heatmap[i, j] < 60 else "black"
            ax.text(j, i, f"{heatmap[i, j]:.0f}", ha="center", va="center",
                    fontsize=9, color=color)
    plt.tight_layout()
    out_path = out_dir / "fig5_model_style_heatmap.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate SCORE benchmark charts")
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help=f"Path to chart_data.json (default: {DEFAULT_DATA})")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help=f"Output directory (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_chart_data(args.data)
    print(f"Loaded {len(data['models'])} models, {len(data['tiers'])} tiers, "
          f"{len(data['styles'])} styles")

    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["figure.figsize"] = (10, 6)

    fig1_model_performance(data, out_dir)
    fig2_model_tier_heatmap(data, out_dir)
    fig3_style_comparison(data, out_dir)
    fig4_tier_comparison(data, out_dir)
    fig5_model_style_heatmap(data, out_dir)

    print("\nAll figures generated successfully!")


if __name__ == "__main__":
    main()