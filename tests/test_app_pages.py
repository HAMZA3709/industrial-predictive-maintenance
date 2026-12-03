"""Exécute réellement chaque page Streamlit (AppTest) et vérifie l'absence d'exception."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = ["Home.py", "pages/1_Data_Explorer.py", "pages/2_RUL_Prediction.py", "pages/3_Sensor_Monitoring.py",
         "pages/4_Sensor_Simulation.py", "pages/5_Anomaly_Detection.py",
         "pages/6_Explainable_AI.py", "pages/7_Digital_Twin.py",
         "pages/8_Maintenance_Planner.py", "pages/9_AI_Assistant.py", "pages/10_Reports.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page, tmp_path, monkeypatch):
    monkeypatch.setenv("PDM_DB_PATH", str(tmp_path / "t.db"))
    at = AppTest.from_file(str(APP / page), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
