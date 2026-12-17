"""Smoke tests for the Streamlit demo. Skipped where the map libraries aren't installed (CI)."""
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("geopandas")
pytest.importorskip("folium")
pytest.importorskip("streamlit_folium")
pytest.importorskip("pyarrow")

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")


def _run():
    return AppTest.from_file(APP, default_timeout=120).run()


def test_app_starts_without_errors_in_every_map_view():
    at = _run()
    assert not at.exception
    for view in ["Observed temperature", "Prediction error", "Predicted temperature"]:
        at.radio(key="map_view").set_value(view).run()
        assert not at.exception, view


def test_priority_ranking_follows_the_weights():
    predictions = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    per_tract = predictions.groupby("unit_id").agg(
        heat=("observed_lst_celsius", "mean"), ndvi=("ndvi", "mean")
    )
    features = json.loads((ROOT / "data" / "processed" / "units.geojson").read_text())["features"]
    name_of = {f["properties"]["unit_id"]: f["properties"]["name"] for f in features}
    at = _run()
    assert not at.exception

    # The ranking table is the first dataframe on the page (the model-metrics table is later).
    # Heat only: the first-ranked tract must be the one with the highest mean temperature.
    at.slider(key="weight_heat").set_value(1.0)
    at.slider(key="weight_veg").set_value(0.0)
    at.run()
    assert not at.exception
    top = at.dataframe[0].value.iloc[0]
    assert top["Rank"] == 1
    assert top["Tract"] == name_of[per_tract["heat"].idxmax()]

    # Vegetation only: the first-ranked tract is the one with the lowest mean NDVI.
    at.slider(key="weight_heat").set_value(0.0)
    at.slider(key="weight_veg").set_value(1.0)
    at.run()
    assert not at.exception
    assert at.dataframe[0].value.iloc[0]["Tract"] == name_of[per_tract["ndvi"].idxmin()]


def test_zero_weights_show_a_message_not_a_crash():
    at = _run()
    at.slider(key="weight_heat").set_value(0.0)
    at.slider(key="weight_veg").set_value(0.0)
    at.run()
    assert not at.exception
    assert any("at least one weight" in i.value for i in at.info)
