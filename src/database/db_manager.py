"""Persistance SQLite (première version). Toutes les requêtes passent par ce module
pour pouvoir migrer vers PostgreSQL en ne changeant que ``connect``."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "app.db"
STATUSES = ("Pending", "In Progress", "Completed")
PRIORITIES = ("Low", "Medium", "High", "Critical")

SCHEMA = """
CREATE TABLE IF NOT EXISTS engines (
    engine_id INTEGER NOT NULL, dataset TEXT NOT NULL, split TEXT, n_cycles INTEGER,
    PRIMARY KEY (engine_id, dataset));
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, dataset TEXT NOT NULL,
    engine_id INTEGER NOT NULL, cycle INTEGER NOT NULL, rf_rul REAL, lstm_rul REAL,
    risk_level TEXT, thresholds TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, dataset TEXT NOT NULL,
    engine_id INTEGER NOT NULL, cycle INTEGER NOT NULL, anomaly_score REAL, top_sensors TEXT);
CREATE TABLE IF NOT EXISTS sensor_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, dataset TEXT NOT NULL,
    engine_id INTEGER NOT NULL, cycle INTEGER NOT NULL, sensor TEXT NOT NULL, value REAL);
CREATE TABLE IF NOT EXISTS maintenance_interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, engine_id INTEGER NOT NULL,
    dataset TEXT NOT NULL, priority TEXT NOT NULL, description TEXT NOT NULL, planned_date TEXT,
    status TEXT NOT NULL DEFAULT 'Pending', updated_at TEXT);
CREATE TABLE IF NOT EXISTS simulation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, dataset TEXT NOT NULL,
    scenario TEXT NOT NULL, base_engine_id INTEGER, params TEXT, rf_rul REAL, lstm_rul REAL,
    ood_warning INTEGER);
"""


def get_db_path() -> Path:
    return Path(os.environ.get("PDM_DB_PATH", DEFAULT_DB))


@contextmanager
def connect(db_path: str | Path | None = None):
    path = Path(db_path) if db_path else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(db_path=None) -> None:
    with connect(db_path) as con:
        con.executescript(SCHEMA)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _insert(table: str, row: dict, db_path=None) -> int:
    cols = ", ".join(row); q = ", ".join("?" for _ in row)
    with connect(db_path) as con:
        return con.execute(f"INSERT INTO {table} ({cols}) VALUES ({q})", list(row.values())).lastrowid


def read_table(table: str, db_path=None, where: str = "", params: tuple = ()) -> pd.DataFrame:
    allowed = {"engines", "predictions", "anomalies", "sensor_history", "maintenance_interventions", "simulation_history"}
    if table not in allowed:
        raise ValueError(f"Table inconnue : {table}")
    with connect(db_path) as con:
        return pd.read_sql_query(f"SELECT * FROM {table} {where} ORDER BY id DESC" if table != "engines" else f"SELECT * FROM {table}", con, params=params)


def upsert_engines(df: pd.DataFrame, dataset: str, db_path=None) -> None:
    rows = [(int(r.engine_id), dataset, r.split, int(r.n_cycles)) for r in df.itertuples()]
    with connect(db_path) as con:
        con.executemany("INSERT OR REPLACE INTO engines (engine_id, dataset, split, n_cycles) VALUES (?,?,?,?)", rows)


def log_prediction(dataset, engine_id, cycle, rf_rul, lstm_rul, risk_level, thresholds="", source="app", db_path=None) -> int:
    return _insert("predictions", dict(created_at=_now(), dataset=dataset, engine_id=int(engine_id), cycle=int(cycle),
                   rf_rul=None if rf_rul is None else float(rf_rul), lstm_rul=None if lstm_rul is None else float(lstm_rul),
                   risk_level=risk_level, thresholds=thresholds, source=source), db_path)


def log_anomalies(df: pd.DataFrame, dataset: str, db_path=None) -> int:
    """df: colonnes engine_id, cycle, anomaly_score, top_sensors."""
    rows = [(_now(), dataset, int(r.engine_id), int(r.cycle), float(r.anomaly_score), str(r.top_sensors)) for r in df.itertuples()]
    with connect(db_path) as con:
        con.executemany("INSERT INTO anomalies (created_at, dataset, engine_id, cycle, anomaly_score, top_sensors) VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def log_sensor_history(df_long: pd.DataFrame, dataset: str, db_path=None) -> int:
    rows = [(_now(), dataset, int(r.engine_id), int(r.cycle), str(r.sensor), float(r.value)) for r in df_long.itertuples()]
    with connect(db_path) as con:
        con.executemany("INSERT INTO sensor_history (created_at, dataset, engine_id, cycle, sensor, value) VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def log_simulation(dataset, scenario, base_engine_id, params: str, rf_rul, lstm_rul, ood_warning: bool, db_path=None) -> int:
    return _insert("simulation_history", dict(created_at=_now(), dataset=dataset, scenario=scenario,
                   base_engine_id=None if base_engine_id is None else int(base_engine_id), params=params,
                   rf_rul=None if rf_rul is None else float(rf_rul), lstm_rul=None if lstm_rul is None else float(lstm_rul),
                   ood_warning=int(ood_warning)), db_path)


def add_intervention(engine_id, dataset, priority, description, planned_date: date | str | None, db_path=None) -> int:
    if priority not in PRIORITIES:
        raise ValueError(f"Priorité invalide : {priority}")
    if not str(description).strip():
        raise ValueError("La description du problème est obligatoire.")
    return _insert("maintenance_interventions", dict(created_at=_now(), engine_id=int(engine_id), dataset=dataset,
                   priority=priority, description=str(description).strip(),
                   planned_date=None if planned_date is None else str(planned_date), status="Pending", updated_at=_now()), db_path)


def update_intervention_status(intervention_id: int, status: str, db_path=None) -> None:
    if status not in STATUSES:
        raise ValueError(f"Statut invalide : {status}")
    with connect(db_path) as con:
        cur = con.execute("UPDATE maintenance_interventions SET status=?, updated_at=? WHERE id=?", (status, _now(), int(intervention_id)))
        if cur.rowcount == 0:
            raise KeyError(f"Intervention {intervention_id} introuvable")


def delete_intervention(intervention_id: int, db_path=None) -> None:
    with connect(db_path) as con:
        cur = con.execute("DELETE FROM maintenance_interventions WHERE id=?", (int(intervention_id),))
        if cur.rowcount == 0:
            raise KeyError(f"Intervention {intervention_id} introuvable")


def clear_table(table: str, db_path=None) -> None:
    if table not in {"predictions", "anomalies", "sensor_history", "simulation_history", "maintenance_interventions"}:
        raise ValueError(f"Table non effaçable : {table}")
    with connect(db_path) as con:
        con.execute(f"DELETE FROM {table}")
