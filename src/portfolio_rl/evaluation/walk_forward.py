"""Calendar-based rolling train/validation/test fold generation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """One rolling fold with calendar blocks and non-scored context starts."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_context_start: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_context_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    n_validation: int
    n_test: int

    def to_record(self) -> dict[str, object]:
        """Return a stable record suitable for CSV/tabular reporting."""
        return {
            "fold": self.fold,
            "train_start": self.train_start.date().isoformat(),
            "train_end": self.train_end.date().isoformat(),
            "validation_context_start": self.validation_context_start.date().isoformat(),
            "validation_start": self.validation_start.date().isoformat(),
            "validation_end": self.validation_end.date().isoformat(),
            "test_context_start": self.test_context_start.date().isoformat(),
            "test_start": self.test_start.date().isoformat(),
            "test_end": self.test_end.date().isoformat(),
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
        }


def generate_walk_forward_folds(
    dates: pd.DatetimeIndex,
    *,
    train_years: int = 5,
    validation_years: int = 1,
    test_years: int = 1,
    slide_years: int = 1,
    context_window: int = 60,
) -> list[WalkForwardFold]:
    """Generate complete rolling folds from an observed return calendar.

    Calendar boundaries use ``DateOffset(years=...)`` rather than fixed row
    counts. Each block is half-open at the conceptual boundary, while the
    reported start/end dates are the first/last observations actually present.
    A final incomplete test year is omitted. Validation and test each retain
    exactly ``context_window`` earlier observations as non-scored feature/CVaR
    context. A training consumer must reserve its first ``context_window``
    rows as internal warm-up.
    """
    _validate_inputs(
        dates,
        train_years=train_years,
        validation_years=validation_years,
        test_years=test_years,
        slide_years=slide_years,
        context_window=context_window,
    )
    anchor = dates[0]
    folds: list[WalkForwardFold] = []
    fold_number = 0

    while True:
        train_boundary_start = anchor + pd.DateOffset(
            years=fold_number * slide_years
        )
        validation_boundary_start = train_boundary_start + pd.DateOffset(
            years=train_years
        )
        test_boundary_start = validation_boundary_start + pd.DateOffset(
            years=validation_years
        )
        test_boundary_end = test_boundary_start + pd.DateOffset(years=test_years)

        # Requiring at least one observed row at/after the conceptual test end
        # proves that the requested test calendar year is fully covered.
        if dates.searchsorted(test_boundary_end, side="left") >= len(dates):
            break

        train = _observations_between(
            dates, train_boundary_start, validation_boundary_start
        )
        validation = _observations_between(
            dates, validation_boundary_start, test_boundary_start
        )
        test = _observations_between(dates, test_boundary_start, test_boundary_end)
        if train.empty or validation.empty or test.empty:
            raise ValueError("a calendar fold contains an empty scored block.")

        validation_position = dates.get_loc(validation[0])
        test_position = dates.get_loc(test[0])
        if validation_position < context_window or test_position < context_window:
            raise ValueError("insufficient context before validation or test.")

        folds.append(
            WalkForwardFold(
                fold=fold_number,
                train_start=train[0],
                train_end=train[-1],
                validation_context_start=dates[
                    validation_position - context_window
                ],
                validation_start=validation[0],
                validation_end=validation[-1],
                test_context_start=dates[test_position - context_window],
                test_start=test[0],
                test_end=test[-1],
                n_train=len(train),
                n_validation=len(validation),
                n_test=len(test),
            )
        )
        fold_number += 1

    if not folds:
        raise ValueError("date range is too short for one complete walk-forward fold.")
    return folds


def folds_to_frame(folds: list[WalkForwardFold]) -> pd.DataFrame:
    """Convert generated folds to the canonical report table."""
    if not folds:
        raise ValueError("folds must be non-empty.")
    return pd.DataFrame([fold.to_record() for fold in folds])


def context_and_evaluation_dates(
    dates: pd.DatetimeIndex,
    *,
    evaluation_start: pd.Timestamp | str,
    evaluation_end: pd.Timestamp | str,
    context_window: int = 60,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return separate context and inclusive scored date indexes."""
    start = pd.Timestamp(evaluation_start)
    end = pd.Timestamp(evaluation_end)
    if start not in dates or end not in dates or start > end:
        raise ValueError("evaluation dates must be ordered members of dates.")
    start_position = dates.get_loc(start)
    end_position = dates.get_loc(end)
    if start_position < context_window:
        raise ValueError("insufficient observations before evaluation_start.")
    context = dates[start_position - context_window : start_position]
    evaluation = dates[start_position : end_position + 1]
    return context, evaluation


def _observations_between(
    dates: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    return dates[(dates >= start) & (dates < end)]


def _validate_inputs(
    dates: pd.DatetimeIndex,
    *,
    train_years: int,
    validation_years: int,
    test_years: int,
    slide_years: int,
    context_window: int,
) -> None:
    if not isinstance(dates, pd.DatetimeIndex) or dates.empty:
        raise ValueError("dates must be a non-empty DatetimeIndex.")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("dates must be sorted and unique.")
    parameters = {
        "train_years": train_years,
        "validation_years": validation_years,
        "test_years": test_years,
        "slide_years": slide_years,
        "context_window": context_window,
    }
    if any(not isinstance(value, int) or value <= 0 for value in parameters.values()):
        raise ValueError("year lengths and context_window must be positive integers.")
