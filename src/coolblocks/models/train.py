"""Train and compare models with spatial group cross-validation.

    python -m coolblocks.models.train [--config configs/config.yaml] [--results-dir results]

Reads  data/processed/features.parquet
Writes (to --results-dir):
  cv_metrics_by_fold.csv, cv_metrics_summary.csv   per-fold and mean/std metrics per model
  pooled_oof_metrics.csv                           metrics on all held-out predictions pooled
  oof_predictions.csv                              every held-out prediction (never in-sample)
  error_by_unit_id.csv, error_by_date.csv          where the selected model is wrong
  cv_run_info.json                                 settings used, for reproducibility

This script does NOT write the files the Streamlit demo reads (predictions.parquet and
run_metadata.json), so running it cannot break a working demo. Use --results-dir to keep a run
separate from the committed results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from coolblocks.config import load_config
from coolblocks.evaluation.leakage import assert_no_group_overlap, forbidden_features
from coolblocks.evaluation.metrics import regression_metrics
from coolblocks.evaluation.splits import spatial_group_splits
from coolblocks.models.registry import build_model

# identifiers and bookkeeping columns that must never be model inputs
IDENTIFIERS = {"unit_id", "tract_id", "scene_id", "date", "platform", "n_clear_pixels", "pct_clear"}
# every form of the target: whichever is not the active target would leak it
TARGET_COLUMNS = {"lst_celsius", "lst_anomaly"}
# date-level weather proxy: only allowed when modeling.use_scene_mean_feature is true
SCENE_MEAN = "scene_mean_lst"
ID_COLUMNS = ("unit_id", "tract_id", "scene_id", "date")


def model_features(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Return the validated predictor list (an allowlist from `features.predictors`).

    Raises ValueError if a predictor could leak the target, a needed column is missing, values
    are missing or non-finite, or the same unit appears twice in one scene.
    """
    features = list(cfg["features"]["predictors"])
    modeling = cfg["modeling"]
    target, group = modeling["target"], modeling["group_column"]

    banned = IDENTIFIERS | TARGET_COLUMNS | {target, group}
    if not modeling.get("use_scene_mean_feature", False):
        banned.add(SCENE_MEAN)
    banned_list = list(cfg["features"].get("exclude_from_model", [])) + sorted(banned)
    leaky = forbidden_features(features, banned_list)
    if not features or len(set(features)) != len(features) or leaky:
        raise ValueError(f"Invalid or leaky predictor list: {features} (not allowed: {leaky})")

    required = features + [target, "unit_id", "scene_id", "date"]
    if group != "unit_id":
        required.append(group)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[required].isna().any().any() or not np.isfinite(df[features + [target]]).all().all():
        raise ValueError("Training columns contain missing or non-finite values")
    # Distinct units can share a holdout group (e.g. block groups in one tract).
    if df.duplicated(["unit_id", "scene_id"]).any():
        raise ValueError("Duplicate spatial unit / scene observations")
    return features


def cross_validate(df: pd.DataFrame, cfg: dict):
    """Spatial group cross-validation for every model in `modeling.models`.

    Returns (folds, predictions, audit):
      folds        one row per (model, fold) with mae, rmse, r2
      predictions  one row per held-out (unit, scene, model), with fold, observed, predicted
      audit        one dict per fold listing train/test units, to prove nothing is shared
    """
    modeling = cfg["modeling"]
    target, group = modeling["target"], modeling["group_column"]
    features = model_features(df, cfg)
    df = df.reset_index(drop=True)
    id_cols = [c for c in ID_COLUMNS if c in df.columns]

    splits = list(spatial_group_splits(df, group, modeling["n_splits"]))
    audit = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        assert_no_group_overlap(df, train_idx, test_idx, group)
        audit.append(
            {
                "fold": fold,
                "group_column": group,
                "train_units": sorted(df.iloc[train_idx]["unit_id"].unique()),
                "test_units": sorted(df.iloc[test_idx]["unit_id"].unique()),
            }
        )

    fold_rows, prediction_frames = [], []
    for name in modeling["models"]:
        for fold, (train_idx, test_idx) in enumerate(splits):
            model = build_model(name, cfg["seed"])
            model.fit(df.iloc[train_idx][features], df.iloc[train_idx][target])
            predicted = model.predict(df.iloc[test_idx][features])
            observed = df.iloc[test_idx][target].to_numpy()
            fold_rows.append({"model": name, "fold": fold, **regression_metrics(observed, predicted)})
            frame = df.iloc[test_idx][id_cols].copy()
            frame["observed"] = observed
            frame["predicted"] = predicted
            frame["residual"] = predicted - observed
            frame["model"] = name
            frame["fold"] = fold
            prediction_frames.append(frame)
    return pd.DataFrame(fold_rows), pd.concat(prediction_frames, ignore_index=True), audit


def run_cv(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-fold metrics only (see cross_validate for predictions and the split audit)."""
    return cross_validate(df, cfg)[0]


def pooled_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"model": name, **regression_metrics(g["observed"], g["predicted"])}
        for name, g in predictions.groupby("model")
    ]
    return pd.DataFrame(rows)


def error_table(predictions: pd.DataFrame, by: str) -> pd.DataFrame:
    out = (
        predictions.assign(abs_error=predictions["residual"].abs())
        .groupby(["model", by])
        .agg(n=("residual", "size"), mae=("abs_error", "mean"), bias=("residual", "mean"))
        .reset_index()
    )
    return out.sort_values(["model", "mae"], ascending=[True, False])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--results-dir", default=None, help="default: paths.results from the config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    np.random.seed(cfg["seed"])

    df = pd.read_parquet(Path(cfg["paths"]["processed"]) / "features.parquet")
    folds, predictions, audit = cross_validate(df, cfg)
    pooled = pooled_metrics(predictions)

    summary = folds.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    selected = summary[("mae", "mean")].idxmin()
    selected_predictions = predictions[predictions["model"] == selected]

    out = Path(args.results_dir or cfg["paths"]["results"])
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "cv_metrics_by_fold.csv", index=False)
    summary.to_csv(out / "cv_metrics_summary.csv")
    pooled.to_csv(out / "pooled_oof_metrics.csv", index=False)
    predictions.to_csv(out / "oof_predictions.csv", index=False)
    error_table(selected_predictions, "unit_id").to_csv(out / "error_by_unit_id.csv", index=False)
    error_table(selected_predictions, "date").to_csv(out / "error_by_date.csv", index=False)
    info = {
        "seed": cfg["seed"],
        "target": cfg["modeling"]["target"],
        "group_column": cfg["modeling"]["group_column"],
        "n_splits": cfg["modeling"]["n_splits"],
        "predictors": cfg["features"]["predictors"],
        "models": cfg["modeling"]["models"],
        "selected_model": selected,
        "selection_rule": "lowest mean spatial-fold MAE",
        "rows": len(df),
        "units": int(df["unit_id"].nunique()),
        "scenes": int(df["scene_id"].nunique()),
        "split_audit": audit,
    }
    (out / "cv_run_info.json").write_text(json.dumps(info, indent=2))

    print(f"Target: {info['target']} | held out by: {info['group_column']} | "
          f"predictors: {info['predictors']}")
    print(summary.round(3))
    print(f"\nSelected model (lowest mean fold MAE): {selected}")
    print(f"Wrote results to {out}/")


if __name__ == "__main__":
    main()
