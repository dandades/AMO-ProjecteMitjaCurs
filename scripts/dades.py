"""
Mòdul de càrrega i preprocessament del conjunt de dades PM100 (Seccions 0 i 0.1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset" / "job_table.parquet"

COLUMNES_PM100 = [
    "job_id",
    "submit_time",
    "eligible_time",
    "start_time",
    "end_time",
    "run_time",
    "num_nodes_req",
    "num_nodes_alloc",
    "num_cores_req",
    "num_gpus_req",
    "mem_req",
    "node_power_consumption",
]


def carregar_dades_pm100(
    filepath: str | Path = DEFAULT_DATASET_PATH,
    limit: int | None = 300,
    max_run_time: int | None = 1800,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Carrega i preprocessa tasques d'un sol node del fitxer Parquet PM100.

    Calcula la potència mitjana, l'energia aproximada E_j ≈ P_mitjana * d_j
    i el temps d'espera observat al sistema original W_j = s_j - a_j.
    """
    df = pd.read_parquet(filepath, columns=COLUMNES_PM100)

    filtre = (
        (df["num_nodes_alloc"] == 1)
        & (df["run_time"] > 0)
        & df["submit_time"].notna()
        & df["start_time"].notna()
    )
    if max_run_time is not None:
        filtre &= df["run_time"] <= max_run_time

    df = df[filtre].sort_values("submit_time").copy()

    def pot_mitjana(valors: Any) -> float:
        if valors is None or len(valors) == 0:
            return np.nan
        return float(np.mean(valors))

    df["mean_power"] = df["node_power_consumption"].apply(pot_mitjana)
    df = df.dropna(subset=["mean_power"])
    df = df[df["mean_power"] > 0].reset_index(drop=True)

    if limit is not None:
        df = df.head(limit).copy()

    t0 = df["submit_time"].iloc[0]
    df["a_i"] = (df["submit_time"] - t0).dt.total_seconds().astype(float)
    df["p_i"] = df["run_time"].astype(float)
    df["energia_obs_J"] = df["mean_power"] * df["p_i"]
    df["espera_orig_s"] = (df["start_time"] - df["submit_time"]).dt.total_seconds().clip(lower=0.0)

    tasques = [
        {"id": int(row.job_id), "a": float(row.a_i), "p": float(row.p_i)}
        for row in df[["job_id", "a_i", "p_i"]].itertuples(index=False)
    ]
    return tasques, df


def construir_nodes_pm100(
    df: pd.DataFrame,
    n_nodes: int = 10,
    factor_idle: float = 0.35,
    tau: float = 60.0,
    factor_e_on: float = 40.0,
) -> dict[str, dict[str, Any]]:
    """Construeix un conjunt de nodes homogenis estimant els paràmetres des de PM100."""
    p_busy = round(float(df["mean_power"].median()), 2)
    p_idle = round(factor_idle * p_busy, 2)
    e_on = round(factor_e_on * p_busy, 2)

    return {
        f"N{k}": {
            "P_busy": p_busy,
            "P_idle": p_idle,
            "P_off": 0.0,
            "E_on": e_on,
            "tau": float(tau),
            "sigma": "idle" if k == 0 else "off",
            "job": None,
            "f": None,
            "r": 0.0 if k == 0 else None,
        }
        for k in range(n_nodes)
    }


def resum_dades(df: pd.DataFrame) -> dict[str, float]:
    """Retorna estadístiques descriptives bàsiques del subconjunt carregat."""
    return {
        "n_tasques": float(len(df)),
        "horitzo_arribades_s": float(df["a_i"].max() - df["a_i"].min()),
        "durada_mitjana_s": float(df["p_i"].mean()),
        "durada_mediana_s": float(df["p_i"].median()),
        "potencia_mediana_W": float(df["mean_power"].median()),
        "energia_exec_obs_MJ": float(df["energia_obs_J"].sum() / 1e6),
        "espera_orig_mitjana_s": float(df["espera_orig_s"].mean()),
    }
