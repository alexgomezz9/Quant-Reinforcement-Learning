"""Fast tests for the frozen V3/V4 sensitivity orchestrator."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from scripts.run_architecture_sensitivity import (
    EXPECTED_SEEDS,
    EXPECTED_VARIANTS,
    V1,
    V2,
    V3,
    V4,
    _expected_config,
    _dataframe_to_markdown,
    _manifest_matches_spec,
    _validate_sensitivity_config,
    architecture_effects,
)


@pytest.mark.parametrize("spec", [V1, V2, V3, V4])
def test_manifest_match_is_defined_by_protocol_not_directory(spec) -> None:
    manifest = {
        "status": "FROZEN_BEFORE_OOS_TEST",
        "expected_trainings": 108,
        "protocol": {
            "policy_net_arch": list(spec.policy_net_arch),
            "action_logit_scale": spec.action_logit_scale,
            "total_timesteps": spec.total_timesteps,
            "seeds": EXPECTED_SEEDS,
            "variants": EXPECTED_VARIANTS,
        },
    }
    assert _manifest_matches_spec(manifest, spec)
    manifest["protocol"]["total_timesteps"] += 1
    assert not _manifest_matches_spec(manifest, spec)


@pytest.mark.parametrize("spec", [V3, V4])
def test_config_snapshot_has_only_predefined_condition_overrides(spec) -> None:
    config = _expected_config(spec)
    _validate_sensitivity_config(config, spec)
    final = config["rl"]["ppo_final"]
    assert final["policy_net_arch"] == [128, 128]
    assert final["total_timesteps"] == spec.total_timesteps
    assert config["rl"]["action_logit_scale"] == spec.action_logit_scale
    assert final["device"] == "cpu"
    assert final["seeds"] == [20, 7, 2020]


def test_config_validation_rejects_post_test_protocol_change() -> None:
    config = _expected_config(V3)
    changed = deepcopy(config)
    changed["rl"]["ppo_final"]["seeds"] = [20]
    with pytest.raises(RuntimeError, match="seeds or reward variants"):
        _validate_sensitivity_config(changed, V3)


def test_architecture_effects_uses_predefined_right_minus_left_contrasts() -> None:
    rows = []
    for experiment_index, experiment in enumerate(["V1", "V2", "V3", "V4"], start=1):
        for variant in EXPECTED_VARIANTS:
            row = {
                "experiment": experiment,
                "strategy": variant["name"],
                "mean_hhi": float(experiment_index),
                "mean_max_weight": float(experiment_index),
            }
            for metric in [
                "annualised_return",
                "annualised_volatility",
                "sharpe_ratio_rf0",
                "sortino_ratio_rf0",
                "max_drawdown",
                "var_loss",
                "cvar_loss_top_k",
                "total_turnover",
                "total_cost_paid",
                "final_wealth",
            ]:
                row[f"{metric}_mean"] = float(experiment_index)
            rows.append(row)
    effects = architecture_effects(pd.DataFrame(rows))
    capacity = effects[
        (effects["contrast"] == "capacity_scale5_steps20480")
        & (effects["strategy"] == "ppo_baseline")
        & (effects["metric"] == "annualised_return")
    ].iloc[0]
    assert capacity["left_experiment"] == "V1"
    assert capacity["right_experiment"] == "V3"
    assert capacity["difference_right_minus_left"] == pytest.approx(2.0)


def test_markdown_rendering_has_no_optional_dependency() -> None:
    rendered = _dataframe_to_markdown(pd.DataFrame({"name": ["V1"], "value": [1.25]}))
    assert "| name | value |" in rendered
    assert "| V1 | 1.250000 |" in rendered
