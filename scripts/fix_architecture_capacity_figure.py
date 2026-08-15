"""Regenerate only the documented V1--V4 capacity-effect comparison figure."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT / "outputs" / "experiments" / "comparison_v1_v2_v3_v4"


def main() -> None:
    source = ROOT / "architecture_effects.csv"
    effects = pd.read_csv(source)
    capacity = effects[
        effects["contrast"].str.startswith("capacity")
        & effects["metric"].isin(["annualised_return", "cvar_loss_top_k"])
    ]
    labels = {
        "ppo_baseline": "Baseline",
        "ppo_cvar_0p079": "CVaR λ=0,079",
        "ppo_cvar_0p16": "CVaR λ=0,16",
    }
    contrasts = [
        ("capacity_scale5_steps20480", "V3−V1", "#C06C2B"),
        ("capacity_scale3_steps40960", "V4−V2", "#2457A6"),
    ]
    figure_dir = ROOT / "figures"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, metric, ylabel in zip(
        axes,
        ["annualised_return", "cvar_loss_top_k"],
        ["Δ retorno anualizado", "Δ CVaR 95 %"],
        strict=True,
    ):
        subset = capacity[capacity["metric"] == metric].set_index(
            ["strategy", "contrast"]
        )["difference_right_minus_left"]
        x = np.arange(len(labels))
        width = 0.36
        for offset, (contrast, legend, color) in enumerate(contrasts):
            values = [subset.loc[(strategy, contrast)] for strategy in labels]
            ax.bar(
                x + (offset - 0.5) * width,
                values,
                width,
                label=legend,
                color=color,
                edgecolor="#333333",
                linewidth=0.5,
            )
        ax.axhline(0, color="#333333", linewidth=0.8, zorder=0)
        ax.set_xticks(x, labels.values(), rotation=20)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Efecto descriptivo de ampliar la red a [128, 128]",
        x=0.06,
        ha="left",
        fontsize=13,
    )
    fig.tight_layout()
    outputs = [
        figure_dir / "05_capacity_effects.png",
        figure_dir / "05_capacity_effects.pdf",
    ]
    fig.savefig(outputs[0], dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outputs[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    correction = {
        "status": "REPORTING_ONLY_CORRECTION",
        "corrected_at_utc": datetime.now(UTC).isoformat(),
        "reason": "legend handle included zero reference line; numeric bars were correct",
        "numeric_results_changed": False,
        "models_or_trajectories_changed": False,
        "source": str(source.relative_to(REPO_ROOT)),
        "source_sha256": _sha256(source),
        "outputs_sha256": {
            str(path.relative_to(REPO_ROOT)): _sha256(path) for path in outputs
        },
    }
    (ROOT / "reporting_correction.json").write_text(
        json.dumps(correction, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
