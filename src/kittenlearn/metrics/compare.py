from collections import Counter
from collections.abc import Sequence
from typing import Any

from kittenlearn.base import Model, _check_is_split
from kittenlearn.datasets import Split
from kittenlearn.exceptions import TaskMismatchError
from kittenlearn.metrics.report import Report
from kittenlearn.wrapper import _FittedElsewhere, fitted_elsewhere


def compare(
    models: Sequence[Any], split: Split, metrics: Sequence[str] | None = None
) -> Report:
    """Evaluate fitted models on one split, side by side.

    Each model goes through the same guards as ``evaluate``: a split a model
    was trained on raises ``DataLeakageError``, and a repeated test
    evaluation warns.

    Parameters
    ----------
    models : sequence of fitted models
        All classifiers or all regressors, our own and wrapped ones alike. A
        model from another library that was fitted without ``kl.wrap`` is
        scored too, on ``split.X``; nothing is known about its training rows,
        so the report notes that they were not checked and its
        ``fit_seconds`` is NaN.
    split : Split
        Usually ``ds.val``; keep ``ds.test`` for the final check.
    metrics : sequence of str, default=None
        As in ``evaluate``; defaults to the metrics of the models' task.

    Returns
    -------
    Report
        One row per model with its metrics and ``fit_seconds``.
    """
    if not models:
        raise ValueError("compare needs at least one model")
    if not all(isinstance(model, Model) for model in models):
        _check_is_split(split)
        models = [
            model if isinstance(model, Model) else fitted_elsewhere(model, split)
            for model in models
        ]
    _check_same_kind(models)
    rows, notes = {}, {}
    for name, model in zip(_row_names(models), models):
        report = model._evaluate(split, metrics, False, stacklevel=3)
        rows[name] = {**report.to_dict(), "fit_seconds": model.fit_seconds_}
        if isinstance(model, _FittedElsewhere):
            notes[name] = "training rows not checked"
    return Report(rows, notes)


def _check_same_kind(models: Sequence[Any]) -> None:
    kinds = {getattr(model, "_estimator_type", None) for model in models}
    if len(kinds) > 1:
        raise TaskMismatchError(
            "compare needs models of one kind, all classifiers or all regressors; "
            f"got {sorted(str(kind) for kind in kinds)}"
        )


def _row_names(models: Sequence[Model]) -> list[str]:
    names = [model._name for model in models]
    counts = Counter(names)
    names = [m._label if counts[n] > 1 else n for n, m in zip(names, models)]
    seen: Counter[str] = Counter()
    unique = []
    for name in names:
        seen[name] += 1
        unique.append(name if seen[name] == 1 else f"{name} #{seen[name]}")
    return unique
