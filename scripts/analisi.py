"""
Mòdul d'anàlisi de resultats i avaluació del model (Secció 6).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from simulador import simular_online


def taula_per_node(resultat: dict[str, Any]) -> pd.DataFrame:
    """Desglossa temps ocupat, repòs, arrencades i energia per cada node."""
    files = []
    for k in resultat["T_busy"]:
        files.append(
            {
                "node": k,
                "T_busy": resultat["T_busy"][k],
                "T_idle": resultat["T_idle"][k],
                "N_on": resultat["N_on"][k],
                "energia": resultat["energia_per_node"][k],
            }
        )
    return pd.DataFrame(files)


def comparar_estrategies(
    nodes: dict[str, dict[str, Any]],
    tasques: list[dict[str, Any]],
    M: int,
    w: float,
    estrategies: list[tuple[str, str, int]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Executa i compara diferents polítiques d'apagada amb mètriques detallades."""
    resultats: dict[str, dict[str, Any]] = {}
    files = []
    for nom, pol, reserva in estrategies:
        res = simular_online(nodes, tasques, M=M, w=w, politica=pol, reserva=reserva)
        resultats[nom] = res
        files.append(
            {
                "estrategia": nom,
                "E_exec": res["energia_exec"],
                "E_repos": res["energia_repos"],
                "E_arr": res["energia_arr"],
                "E_total": res["energia"],
                "arrencades": sum(res["N_on"].values()),
                "espera_total": res["espera"],
                "espera_mitjana": res["espera_mitjana"],
                "espera_max": res["espera_max"],
                "penal_espera": res["penalitzacio_espera"],
                "objectiu": res["objectiu"],
            }
        )

    df = pd.DataFrame(files)
    ref = df.loc[df["estrategia"].str.contains("mai", case=False), "E_total"]
    if not ref.empty and float(ref.iloc[0]) > 0:
        e_base = float(ref.iloc[0])
        df["estalvi_vs_mai_%"] = (1.0 - df["E_total"] / e_base) * 100.0
    return df, resultats


def estudiar_sensibilitat_w(
    nodes: dict[str, dict[str, Any]],
    tasques: list[dict[str, Any]],
    M: int,
    valors_w: list[float],
    estrategies: list[tuple[str, str, int]],
) -> pd.DataFrame:
    """Analitza la influència del paràmetre w sobre energia, espera i objectiu."""
    files = []
    for w in valors_w:
        for nom, pol, reserva in estrategies:
            res = simular_online(nodes, tasques, M=M, w=w, politica=pol, reserva=reserva)
            files.append(
                {
                    "w": w,
                    "estrategia": nom,
                    "E_total": res["energia"],
                    "E_repos": res["energia_repos"],
                    "E_arr": res["energia_arr"],
                    "espera_total": res["espera"],
                    "espera_mitjana": res["espera_mitjana"],
                    "objectiu": res["objectiu"],
                }
            )
    return pd.DataFrame(files)


def resum_interpretacio(df_comp: pd.DataFrame, unitat_energia: str = "u", unitat_temps: str = "u") -> list[str]:
    """Genera conclusions automàtiques a partir de la taula comparativa d'estratègies."""
    millor_obj = df_comp.loc[df_comp["objectiu"].idxmin()]
    millor_e = df_comp.loc[df_comp["E_total"].idxmin()]
    millor_w = df_comp.loc[df_comp["espera_total"].idxmin()]

    linies = [
        f"- Millor valor objectiu global: '{millor_obj['estrategia']}' ({millor_obj['objectiu']:.2f}).",
        f"- Menor consum energètic: '{millor_e['estrategia']}' ({millor_e['E_total']:.2f} {unitat_energia}).",
        f"- Menor espera total: '{millor_w['estrategia']}' ({millor_w['espera_total']:.2f} {unitat_temps}).",
    ]
    if "estalvi_vs_mai_%" in df_comp.columns:
        millor_estalvi = df_comp.loc[df_comp["estalvi_vs_mai_%"].idxmax()]
        linies.append(
            f"- Màxim estalvi energètic respecte a no apagar mai: "
            f"{millor_estalvi['estalvi_vs_mai_%']:.2f}% amb '{millor_estalvi['estrategia']}'."
        )
    return linies


def comparar_heterogeni_homogeni(
    nodes_het: dict[str, dict[str, Any]],
    nodes_hom: dict[str, dict[str, Any]],
    tasques: list[dict[str, Any]],
    M: int,
    w: float,
    estrategies: list[tuple[str, str, int]],
) -> pd.DataFrame:
    """Compara cada estratègia amb nodes heterogenis i homogenis (mateixa potència mitjana).

    Retorna una fila per estratègia amb les mètriques de les dues configuracions
    i la variació relativa (%) de l'heterogeni respecte de l'homogeni.
    """
    df_het, _ = comparar_estrategies(nodes_het, tasques, M=M, w=w, estrategies=estrategies)
    df_hom, _ = comparar_estrategies(nodes_hom, tasques, M=M, w=w, estrategies=estrategies)
    cols = ["E_exec", "E_total", "espera_mitjana", "objectiu"]
    df = df_het[["estrategia"] + cols].merge(
        df_hom[["estrategia"] + cols], on="estrategia", suffixes=("_het", "_hom")
    )
    for c in ["E_exec", "E_total", "objectiu"]:
        df[f"var_{c}_%"] = (df[f"{c}_het"] / df[f"{c}_hom"] - 1.0) * 100.0
    return df


def estudiar_sensibilitat_parametres(
    perfils: pd.DataFrame,
    tasques: list[dict[str, Any]],
    M: int,
    w: float,
    estrategies: list[tuple[str, str, int]],
    base: dict[str, float],
    variacions: dict[str, list[float]],
    n_nodes: int = 12,
) -> pd.DataFrame:
    """Analitza la sensibilitat als paràmetres no observats a PM100.

    Es varia un paràmetre cada vegada (`factor_idle`, `factor_e_on` o `tau`)
    mantenint els altres al valor de `base`, es reconstrueixen els nodes
    heterogenis i es tornen a comparar les estratègies.
    """
    from dades import construir_nodes_pm100_heterogenis

    files = []
    cache: dict[tuple[float, float, float], pd.DataFrame] = {}
    for parametre, valors in variacions.items():
        for valor in valors:
            config = {**base, parametre: valor}
            clau = (config["factor_idle"], config["factor_e_on"], config["tau"])
            if clau not in cache:
                nodes = construir_nodes_pm100_heterogenis(perfils, n_nodes=n_nodes, **config)
                cache[clau], _ = comparar_estrategies(nodes, tasques, M=M, w=w, estrategies=estrategies)
            df = cache[clau].copy()
            df.insert(0, "valor", valor)
            df.insert(0, "parametre", parametre)
            df["T_k_s"] = config["factor_e_on"] / config["factor_idle"]
            df["millor_objectiu"] = df["objectiu"] == df["objectiu"].min()
            files.append(df)
    return pd.concat(files, ignore_index=True)
