"""Fast tests for definitive experiment aggregation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.run_final_experiment import (
    RUN_METRIC_COLUMNS,
    _add_concatenated_wealth,
    _fold_summary,
    _manifest_digest,
)


def test_manifest_digest_ignores_only_its_own_digest_field() -> None:
    manifest = {
        "status": "FROZEN_BEFORE_OOS_TEST",
        "protocol": {"seeds": [20, 7, 2020]},
    }
    digest = _manifest_digest(manifest)
    manifest["manifest_sha256"] = digest
    assert _manifest_digest(manifest) == digest
    manifest["protocol"]["seeds"] = [20]
    assert _manifest_digest(manifest) != digest


def test_concatenated_wealth_recompounds_chronological_returns() -> None:
    frame = pd.DataFrame(
        {
            "strategy": ["ppo_baseline"] * 3,
            "seed": [20] * 3,
            "period_start": pd.date_range("2020-01-01", periods=3),
            "period_end": pd.date_range("2020-01-02", periods=3),
            "net_return": [0.10, -0.10, 0.05],
        }
    )
    result = _add_concatenated_wealth(frame)
    assert result["oos_wealth"].to_list() == pytest.approx([1.1, 0.99, 1.0395])
    assert result["oos_drawdown"].to_list() == pytest.approx([0.0, -0.1, -0.055])


def test_fold_summary_uses_three_seed_mean_and_sample_std() -> None:
    rows = []
    for seed, value in zip([20, 7, 2020], [1.0, 2.0, 3.0], strict=True):
        row = {"fold": 0, "variant": "ppo_baseline", "seed": seed}
        row.update({metric: value for metric in RUN_METRIC_COLUMNS})
        rows.append(row)
    summary = _fold_summary(pd.DataFrame(rows))
    assert summary.loc[0, "n_seeds"] == 3
    assert summary.loc[0, "cumulative_return_mean"] == pytest.approx(2.0)
    assert summary.loc[0, "cumulative_return_std"] == pytest.approx(1.0)
    assert np.isfinite(summary.filter(like="_std").to_numpy()).all()
