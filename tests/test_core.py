"""Unit & pipeline tests for Grid Stress Forecaster."""

import glob
import os
import re
import numpy as np
import pandas as pd
from scripts.data_collection import generate_synthetic_benchmark_dataset
from scripts.feature_engineering import EnergyFeatureEngineer
from scripts.utils import calculate_classification_metrics, calculate_regression_metrics, load_config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_metrics_calculators():
    y_true = np.array([100.0, 300.0, 50.0, 400.0])
    y_pred = np.array([110.0, 280.0, 60.0, 390.0])
    reg = calculate_regression_metrics(y_true, y_pred)
    assert reg["MAE"] > 0 and reg["RMSE"] >= reg["MAE"]

    cls = calculate_classification_metrics(y_true, y_pred, threshold=250.0)
    assert cls["Precision"] == 1.0 and cls["Recall"] == 1.0 and cls["F1_Score"] == 1.0


def test_synthetic_dataset_and_feature_engineering(tmp_path):
    cfg = load_config()
    df = generate_synthetic_benchmark_dataset(
        start_date="2023-01-01",
        end_date="2023-01-05 23:00",
        output_path=str(tmp_path / "grid.parquet"),
        seed=42,
    )
    assert len(df) == 5 * 24
    assert {"timestamp", "curtailment_mw"}.issubset(df.columns)

    eng = EnergyFeatureEngineer(config=cfg)
    df_feat = eng.add_cyclical_calendar_features(df.copy())
    df_feat = eng.add_solar_elevation_angle(df_feat)
    assert {"hour_sin", "hour_cos", "solar_elevation_deg"}.issubset(df_feat.columns)


def test_backtesting_import_and_sql():
    import scripts.backtesting as bt  # verifies no NameError on Optional
    assert hasattr(bt, "RollingWindowBacktester")
    for sf in glob.glob(os.path.join(REPO_ROOT, "sql", "*.sql")):
        txt = open(sf, encoding="utf-8").read()
        assert txt.count("(") == txt.count(")")
        assert re.search(r"\b(CREATE|SELECT|WITH)\b", txt.upper())
