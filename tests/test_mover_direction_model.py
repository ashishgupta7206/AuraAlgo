import numpy as np
import pandas as pd
import pytest

from kronos_dhan.ml.mover_direction_model import (
    DirectionLabelSpec,
    NestedMoverDirectionModel,
    SessionBlockReliability,
    build_same_session_direction_labels,
    grouped_nested_walk_forward_splits,
    probability_metrics,
    session_uniqueness_weights,
)


def test_same_session_labels_keep_unavailable_and_cross_close_explicit():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-01-05", "2026-01-05", "2026-01-05"]
            ),
            "decision_time": pd.to_datetime(
                [
                    "2026-01-05 13:45",
                    "2026-01-05 15:00",
                    "2026-01-05 13:45",
                ]
            ),
            "direction_return": [0.08, 0.20, np.nan],
            "direction_available": [1, 1, 0],
        }
    )
    labels = build_same_session_direction_labels(
        frame,
        specs=(
            DirectionLabelSpec(
                "medium",
                "direction_return",
                "direction_available",
                60,
            ),
        ),
        minimum_move_bps=5,
    )
    assert labels["label_medium"].iloc[0] == 1
    assert labels["label_medium_status"].iloc[0] == "available"
    assert np.isnan(labels["label_medium"].iloc[1])
    assert (
        labels["label_medium_status"].iloc[1]
        == "crosses_session_close"
    )
    assert np.isnan(labels["label_medium"].iloc[2])
    assert (
        labels["label_medium_status"].iloc[2]
        == "future_unavailable"
    )


def test_session_weights_give_each_day_unit_total_weight():
    sessions = pd.Series(
        pd.to_datetime(
            [
                "2026-01-01",
                "2026-01-01",
                "2026-01-01",
                "2026-01-02",
            ]
        )
    )
    weights = session_uniqueness_weights(sessions)
    assert weights.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1])
    totals = pd.DataFrame(
        {"session": sessions, "weight": weights}
    ).groupby("session")["weight"].sum()
    assert totals.tolist() == pytest.approx([1, 1])


def test_selection_losses_weight_each_session_equally():
    labels = np.array([1] * 10 + [0], dtype=float)
    probabilities = np.array([0.9] * 11, dtype=float)
    sessions = pd.Series(
        pd.to_datetime(["2026-01-01"] * 10 + ["2026-01-02"])
    )
    groups = pd.DataFrame(
        {"session": sessions, "checkpoint": "09:45"}
    )
    metrics = probability_metrics(
        labels,
        probabilities,
        rank_groups=groups,
        sessions=sessions,
    )
    assert metrics["selection_loss_weighting"] == "session_equal"
    assert metrics["n_sessions"] == 2
    assert metrics["brier"] == pytest.approx((0.01 + 0.81) / 2)
    assert metrics["log_loss"] == pytest.approx(
        (-np.log(0.9) - np.log(0.1)) / 2
    )


def test_nested_splits_never_mix_sessions_and_apply_embargo():
    days = pd.bdate_range("2024-01-01", periods=180)
    sessions = pd.Series(np.repeat(days, 3))
    times = sessions + pd.to_timedelta(
        np.tile([585, 645, 705], len(days)), unit="m"
    )
    end_times = times + pd.Timedelta(minutes=60)
    order = np.argsort(times.to_numpy(), kind="stable")
    times = times.iloc[order].reset_index(drop=True)
    end_times = end_times.iloc[order].reset_index(drop=True)
    sessions = sessions.iloc[order].reset_index(drop=True)
    folds = grouped_nested_walk_forward_splits(
        times,
        end_times,
        sessions,
        n_splits=3,
        embargo_days=2,
        min_fit_sessions=20,
        min_calibration_sessions=8,
        min_validation_sessions=8,
        min_test_sessions=8,
    )
    assert len(folds) == 3
    for fold in folds:
        blocks = [
            set(sessions.iloc[index])
            for index in (
                fold.fit_idx,
                fold.calibration_idx,
                fold.validation_idx,
                fold.test_idx,
            )
        ]
        for left in range(len(blocks)):
            for right in range(left + 1, len(blocks)):
                assert blocks[left].isdisjoint(blocks[right])
        assert (
            times.iloc[fold.fit_idx].max()
            < times.iloc[fold.calibration_idx].min()
            - pd.Timedelta(days=2)
        )
        assert (
            times.iloc[fold.calibration_idx].max()
            < times.iloc[fold.validation_idx].min()
            - pd.Timedelta(days=2)
        )
        assert (
            times.iloc[fold.validation_idx].max()
            < times.iloc[fold.test_idx].min()
            - pd.Timedelta(days=2)
        )


def test_reliability_uses_session_blocks_not_candidate_row_count():
    probability = np.full(101, 0.65)
    labels = np.r_[np.ones(100), 0]
    sessions = pd.Series(
        pd.to_datetime(["2026-01-01"] * 100 + ["2026-01-02"])
    )
    reliability = SessionBlockReliability(
        bins=5, min_sessions=1
    ).fit(probability, labels, sessions)
    row = reliability.table.loc[3]
    assert row["n_rows"] == 101
    assert row["n_sessions"] == 2
    assert row["session_hit_rate"] == pytest.approx(0.5)
    assert reliability.lower_bound(np.array([0.65]))[0] <= 0.5


def _synthetic_mover_frame(seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=210)
    rows = []
    checkpoints = ("09:45", "10:45", "11:45")
    for day_number, day in enumerate(days):
        market_shock = rng.normal(0, 0.25)
        for candidate in range(4):
            checkpoint = checkpoints[candidate % len(checkpoints)]
            hour, minute = map(int, checkpoint.split(":"))
            decision = day + pd.Timedelta(hours=hour, minutes=minute)
            mover = rng.normal()
            kronos = 0.8 * mover + rng.normal(0, 0.5)
            latent = (
                0.20 * mover
                + 1.00 * kronos
                + market_shock
                + rng.normal(0, 0.75)
            )
            rows.append(
                {
                    "date": day,
                    "decision_time": decision,
                    "label_end": decision + pd.Timedelta(minutes=60),
                    "desired_direction": (
                        "call" if candidate % 2 == 0 else "put"
                    ),
                    "checkpoint": checkpoint,
                    "symbol": f"S{candidate}",
                    "candidate_key": f"{day.date()}|{checkpoint}|S{candidate}",
                    "mover_return": mover,
                    "volume_ratio": abs(mover) + rng.normal(0, 0.1),
                    "kronos_direction_q50": kronos,
                    "kronos_p_direction": 1 / (1 + np.exp(-kronos)),
                    "label": float(latent > 0),
                }
            )
    frame = pd.DataFrame(rows)
    # One row must stay in the returned ledger but must never be fitted/scored.
    frame.loc[0, "label"] = np.nan
    return frame


def _evaluate(frame: pd.DataFrame) -> tuple[NestedMoverDirectionModel, pd.DataFrame]:
    model = NestedMoverDirectionModel(
        seed=11,
        backends=("logistic",),
        reliability_bins=5,
        reliability_min_sessions=3,
    )
    oos = model.evaluate(
        frame,
        label_column="label",
        end_time_column="label_end",
        baseline_features=("mover_return", "volume_ratio"),
        kronos_features=(
            "kronos_direction_q50",
            "kronos_p_direction",
        ),
        n_splits=3,
        embargo_days=1,
        min_fit_sessions=20,
        min_calibration_sessions=8,
        min_validation_sessions=8,
        min_test_sessions=8,
    )
    return model, oos


def test_evaluation_returns_warmup_and_all_three_oos_challengers():
    frame = _synthetic_mover_frame()
    model, oos = _evaluate(frame)
    assert len(oos) > len(frame)
    unavailable = oos[oos["source_position"].eq(0)]
    assert len(unavailable) == 1
    assert unavailable.iloc[0]["score_status"] == "label_unavailable"
    assert unavailable.iloc[0]["split_role"] == "unscored"
    assert oos["score_status"].eq("warmup_unscored").any()
    assert oos["score_status"].eq("scored").any()
    assert {"validation", "test", "unscored"}.issubset(
        set(oos["split_role"])
    )
    scored_by_fold = oos[oos["score_status"].eq("scored")].groupby(
        "evaluation_fold"
    )["split_role"].unique()
    assert all(
        {"validation", "test"}.issubset(set(roles))
        for roles in scored_by_fold
    )
    expected = {
        "p_challenger__side_time_base_rate",
        "p_challenger__mover_history_logistic",
        "p_challenger__baseline_plus_kronos_logistic",
    }
    assert expected.issubset(oos.columns)
    scored = oos[oos["score_status"].eq("scored")]
    assert scored[list(expected)].notna().all().all()
    assert scored["probability"].between(0, 1).all()
    assert (
        scored["probability_lower"] <= scored["probability"]
    ).all()
    assert scored["probability_lower_fit_role"].eq("calibration").all()
    assert scored["calibration_method"].notna().all()
    assert set(
        value["tier"]
        for value in model.metrics["challenger_oos"].values()
    ) == {
        "side_time_base_rate",
        "mover_history",
        "baseline_plus_kronos",
    }
    for metrics in model.metrics["challenger_oos"].values():
        assert {"brier", "log_loss", "auc", "rank_ic_mean"}.issubset(
            metrics
        )
    assert model.metrics["probability_lower_fit_role"] == "calibration"
    assert all(
        row.get("probability_lower_fit_role") == "calibration"
        for row in model.metrics["folds"]
        if row["status"] == "scored"
    )


def test_final_test_labels_cannot_change_final_fold_selection_or_predictions():
    frame = _synthetic_mover_frame(seed=17)
    _, original = _evaluate(frame)
    final_fold = int(original["evaluation_fold"].dropna().max())
    original_final_test = original[
        original["evaluation_fold"].eq(final_fold)
        & original["split_role"].eq("test")
    ].copy()
    final_positions = original_final_test["source_position"].astype(int)
    changed = frame.copy()
    changed.loc[final_positions, "label"] = (
        1 - changed.loc[final_positions, "label"]
    )
    _, rerun = _evaluate(changed)
    rerun_final_test = rerun[
        rerun["evaluation_fold"].eq(final_fold)
        & rerun["split_role"].eq("test")
    ].copy()
    columns = [
        "selected_candidate",
        "selected_tier",
        "probability",
        "probability_lower",
        "p_challenger__side_time_base_rate",
        "p_challenger__mover_history_logistic",
        "p_challenger__baseline_plus_kronos_logistic",
    ]
    pd.testing.assert_frame_equal(
        original_final_test[columns].reset_index(drop=True),
        rerun_final_test[columns].reset_index(drop=True),
        check_dtype=False,
    )


def test_validation_predictions_are_fitted_before_validation_labels():
    frame = _synthetic_mover_frame(seed=29)
    _, original = _evaluate(frame)
    final_fold = int(original["evaluation_fold"].dropna().max())
    original_validation = original[
        original["evaluation_fold"].eq(final_fold)
        & original["split_role"].eq("validation")
    ].copy()
    validation_positions = original_validation[
        "source_position"
    ].astype(int)
    changed = frame.copy()
    changed.loc[validation_positions, "label"] = (
        1 - changed.loc[validation_positions, "label"]
    )
    _, rerun = _evaluate(changed)
    rerun_validation = rerun[
        rerun["evaluation_fold"].eq(final_fold)
        & rerun["split_role"].eq("validation")
    ].copy()
    challenger_columns = [
        "p_challenger__side_time_base_rate",
        "p_challenger__mover_history_logistic",
        "p_challenger__baseline_plus_kronos_logistic",
    ]
    pd.testing.assert_frame_equal(
        original_validation[
            ["source_position", *challenger_columns]
        ].reset_index(drop=True),
        rerun_validation[
            ["source_position", *challenger_columns]
        ].reset_index(drop=True),
        check_dtype=False,
    )


def test_final_fit_predict_and_non_default_source_index():
    frame = _synthetic_mover_frame(seed=23)
    frame.index = pd.Index(
        [f"row-{number}" for number in range(len(frame))],
        name="episode_row",
    )
    model = NestedMoverDirectionModel(
        seed=4,
        backends=("logistic",),
        reliability_bins=5,
        reliability_min_sessions=3,
    )
    metrics = model.fit_final(
        frame,
        label_column="label",
        end_time_column="label_end",
        baseline_features=("mover_return", "volume_ratio"),
        kronos_features=(
            "kronos_direction_q50",
            "kronos_p_direction",
        ),
        embargo_days=1,
        min_fit_sessions=20,
        min_calibration_sessions=8,
        min_validation_sessions=8,
    )
    prediction = model.predict(frame.tail(7))
    assert metrics["status"] == "research_only"
    assert prediction.index.equals(frame.tail(7).index)
    assert prediction["probability"].between(0, 1).all()
    assert (
        prediction["probability_lower"] <= prediction["probability"]
    ).all()


def test_rejects_realized_or_label_columns_as_features():
    frame = _synthetic_mover_frame()
    model = NestedMoverDirectionModel(backends=("logistic",))
    with pytest.raises(ValueError, match="post-decision"):
        model.evaluate(
            frame,
            label_column="label",
            end_time_column="label_end",
            baseline_features=("realized_1m_15_direction_pct",),
            kronos_features=("kronos_p_direction",),
            n_splits=2,
        )
