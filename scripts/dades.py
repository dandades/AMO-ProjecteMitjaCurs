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


def perfils_nodes_pm100(
    filepath: str | Path = DEFAULT_DATASET_PATH,
    min_tasques: int = 50,
) -> pd.DataFrame:
    """Estima la potència en execució de cada node real de PM100.

    Per a cada node físic (columna `nodes`) es pren la mediana de la potència
    mitjana de les tasques d'un sol node que s'hi han executat. Només es
    conserven els nodes amb almenys `min_tasques` tasques, perquè l'estimació
    sigui robusta. Retorna un DataFrame ordenat per `P_busy` ascendent amb les
    columnes `node_real`, `n_tasques` i `P_busy`.
    """
    df = pd.read_parquet(
        filepath,
        columns=["nodes", "num_nodes_alloc", "run_time", "node_power_consumption"],
    )
    df = df[(df["num_nodes_alloc"] == 1) & (df["run_time"] > 0)].copy()
    df = df[df["nodes"].apply(lambda v: v is not None and len(v) == 1)]
    df["node_real"] = df["nodes"].apply(lambda v: int(v[0]))
    df["mean_power"] = df["node_power_consumption"].apply(
        lambda v: float(np.mean(v)) if v is not None and len(v) > 0 else np.nan
    )
    df = df.dropna(subset=["mean_power"])
    df = df[df["mean_power"] > 0]

    perfils = (
        df.groupby("node_real")["mean_power"]
        .agg(n_tasques="count", P_busy="median")
        .reset_index()
    )
    perfils = perfils[perfils["n_tasques"] >= min_tasques]
    return perfils.sort_values("P_busy").reset_index(drop=True)


def construir_nodes_pm100_heterogenis(
    perfils: pd.DataFrame,
    n_nodes: int = 12,
    factor_idle: float = 0.35,
    tau: float = 60.0,
    factor_e_on: float = 40.0,
) -> dict[str, dict[str, Any]]:
    """Construeix un conjunt de nodes heterogenis a partir de nodes reals de PM100.

    Es trien `n_nodes` nodes repartits uniformement entre els quantils de
    `P_busy` (del més eficient al que consumeix més), de manera que el conjunt
    cobreix tota la variabilitat observada. Per a cada node k:
      - P_busy_k = mediana de la potència observada al node real.
      - P_idle_k = factor_idle * P_busy_k   (no observat a PM100: estimat).
      - E_on_k   = factor_e_on * P_busy_k   (no observat a PM100: estimat).
      - tau_k    = tau                       (no observat a PM100: comú).
    El node de menor consum comença en repòs i la resta comencen apagats.
    """
    if len(perfils) < n_nodes:
        raise ValueError(f"Només hi ha {len(perfils)} nodes elegibles; se'n demanen {n_nodes}.")

    perfils = perfils.sort_values("P_busy").reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(perfils) - 1, n_nodes)).astype(int))
    seleccio = perfils.iloc[idx]

    nodes: dict[str, dict[str, Any]] = {}
    for pos, fila in enumerate(seleccio.itertuples(index=False)):
        p_busy = round(float(fila.P_busy), 2)
        nodes[f"N{int(fila.node_real)}"] = {
            "node_real": int(fila.node_real),
            "P_busy": p_busy,
            "P_idle": round(factor_idle * p_busy, 2),
            "P_off": 0.0,
            "E_on": round(factor_e_on * p_busy, 2),
            "tau": float(tau),
            "sigma": "idle" if pos == 0 else "off",
            "job": None,
            "f": None,
            "r": 0.0 if pos == 0 else None,
        }
    return nodes


def homogeneitzar_nodes(nodes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Retorna una còpia dels nodes on tots tenen els paràmetres mitjans del conjunt.

    Es conserven els identificadors i l'estat inicial de cada node; només
    s'igualen P_busy, P_idle, P_off, E_on i tau a la mitjana del conjunt.
    Serveix per comparar un conjunt heterogeni amb un d'homogeni de la
    mateixa potència mitjana, de manera que l'única diferència sigui
    l'heterogeneïtat.
    """
    params = ["P_busy", "P_idle", "P_off", "E_on", "tau"]
    mitjanes = {p: round(float(np.mean([n.get(p, 0.0) for n in nodes.values()])), 2) for p in params}
    return {k: {**n, **mitjanes} for k, n in nodes.items()}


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
