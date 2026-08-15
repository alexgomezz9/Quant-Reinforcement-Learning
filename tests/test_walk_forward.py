"""Tests for calendar-based rolling walk-forward folds."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio_rl.evaluation.walk_forward import (
    context_and_evaluation_dates,
    folds_to_frame,
    generate_walk_forward_folds,
)


@pytest.fixture
def real_span_calendar() -> pd.DatetimeIndex:
    return pd.date_range("2007-01-12", "2025-12-30", freq="B", name="Date")


def test_generates_only_complete_calendar_folds(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    folds = generate_walk_forward_folds(real_span_calendar)
    assert len(folds) == 12
    assert folds[0].train_start == pd.Timestamp("2007-01-12")
    assert folds[0].test_end < pd.Timestamp("2014-01-12")
    assert folds[-1].test_start >= pd.Timestamp("2024-01-12")
    assert folds[-1].test_end < pd.Timestamp("2025-01-12")


def test_train_window_is_rolling_not_expanding(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    first, second = generate_walk_forward_folds(real_span_calendar)[:2]
    assert second.train_start >= first.train_start + pd.DateOffset(years=1)
    assert second.train_end >= first.train_end + pd.DateOffset(years=1)


def test_scored_blocks_do_not_overlap_within_fold(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    for fold in generate_walk_forward_folds(real_span_calendar):
        assert fold.train_end < fold.validation_start
        assert fold.validation_end < fold.test_start


def test_context_is_exactly_sixty_prior_non_scored_rows(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    fold = generate_walk_forward_folds(real_span_calendar)[0]
    validation_context, validation = context_and_evaluation_dates(
        real_span_calendar,
        evaluation_start=fold.validation_start,
        evaluation_end=fold.validation_end,
    )
    test_context, test = context_and_evaluation_dates(
        real_span_calendar,
        evaluation_start=fold.test_start,
        evaluation_end=fold.test_end,
    )
    assert len(validation_context) == len(test_context) == 60
    assert validation_context.intersection(validation).empty
    assert test_context.intersection(test).empty
    assert validation_context[-1] < validation[0]
    assert test_context[-1] < test[0]


def test_test_periods_do_not_overlap_across_folds(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    folds = generate_walk_forward_folds(real_span_calendar)
    for previous, current in zip(folds[:-1], folds[1:], strict=True):
        assert previous.test_end < current.test_start


def test_report_counts_match_calendar_selections(
    real_span_calendar: pd.DatetimeIndex,
) -> None:
    folds = generate_walk_forward_folds(real_span_calendar)
    table = folds_to_frame(folds)
    assert table.loc[0, "n_train"] == sum(
        (real_span_calendar >= folds[0].train_start)
        & (real_span_calendar <= folds[0].train_end)
    )
    assert table.loc[0, "n_validation"] == sum(
        (real_span_calendar >= folds[0].validation_start)
        & (real_span_calendar <= folds[0].validation_end)
    )
    assert table.loc[0, "n_test"] == sum(
        (real_span_calendar >= folds[0].test_start)
        & (real_span_calendar <= folds[0].test_end)
    )


def test_short_history_is_rejected() -> None:
    dates = pd.date_range("2020-01-01", "2025-01-01", freq="B")
    with pytest.raises(ValueError, match="too short"):
        generate_walk_forward_folds(dates)
