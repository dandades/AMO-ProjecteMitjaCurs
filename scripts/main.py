"""
Punt d'entrada per executar les proves del model, l'exemple numèric del PDF
i l'avaluació i anàlisi sobre el conjunt de dades PM100 (Secció 6).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analisi import (
    comparar_estrategies,
    comparar_heterogeni_homogeni,
    estudiar_sensibilitat_parametres,
    estudiar_sensibilitat_w,
    resum_interpretacio,
    taula_per_node,
)
from dades import (
    DEFAULT_DATASET_PATH,
    carregar_dades_pm100,
    construir_nodes_pm100_heterogenis,
    homogeneitzar_nodes,
    perfils_nodes_pm100,
    resum_dades,
)
from decisio import decidir_assignacio_simultania, decidir_una_tasca, llindar_apagada
from simulador import simular_online


def _nodes_exemple() -> dict[str, dict]:
    return {
        "A": {"id": "A", "P_busy": 10.0, "P_idle": 5.0, "P_off": 0.0, "E_on": 15.0, "tau": 1.0, "sigma": "idle", "job": None, "f": None, "r": 0.0},
        "B": {"id": "B", "P_busy": 8.0, "P_idle": 4.0, "P_off": 0.0, "E_on": 12.0, "tau": 1.0, "sigma": "off", "job": None, "f": None, "r": None},
        "C": {"id": "C", "P_busy": 10.0, "P_idle": 5.0, "P_off": 0.0, "E_on": 15.0, "tau": 1.0, "sigma": "off", "job": None, "f": None, "r": None},
    }


def _tasques_exemple() -> list[dict]:
    return [
        {"id": "J1", "a": 0.0, "p": 4.0},
        {"id": "J2", "a": 1.0, "p": 5.0},
        {"id": "J3", "a": 3.0, "p": 2.0},
        {"id": "J4", "a": 8.0, "p": 3.0},
    ]


def executar_proves() -> None:
    """Executa proves unitàries i d'integració per validar que el model funciona."""
    nodes = _nodes_exemple()
    tasques = _tasques_exemple()

    # 1. Verificació del llindar d'apagada (Secció 5.5)
    assert llindar_apagada(nodes["A"], "llindar") == 3.0
    assert llindar_apagada(nodes["B"], "immediata") == 0.0
    assert llindar_apagada(nodes["C"], "mai") == float("inf")

    # 2. Verificació de la decisió d'arribada individual (Secció 5.2)
    accio, node_id = decidir_una_tasca(nodes, tasques[0], t=0.0, M=2, w=6.0)
    assert (accio, node_id) == ("idle", "A")

    # 3. Verificació del MILP binari simultani respectant M (Secció 5.3)
    sim_tasques = [{"id": "S1", "a": 0.0, "p": 4.0}, {"id": "S2", "a": 0.0, "p": 4.0}, {"id": "S3", "a": 0.0, "p": 4.0}]
    decisions = decidir_assignacio_simultania(nodes, sim_tasques, t=0.0, M=2, w=6.0)
    assignats = [acc for _, acc, _ in decisions if acc != "queue"]
    en_cua = [acc for _, acc, _ in decisions if acc == "queue"]
    assert len(assignats) == 2 and len(en_cua) == 1

    # 4. Verificació exacta de l'exemple numèric del PDF (Secció 6)
    res_llindar = simular_online(nodes, tasques, M=2, w=6.0, politica="llindar")
    assert res_llindar["energia"] == 167.0
    assert res_llindar["espera"] == 2.0
    assert res_llindar["objectiu"] == 179.0
    assert res_llindar["max_on_observat"] <= 2

    res_immediata = simular_online(nodes, tasques, M=2, w=6.0, politica="immediata")
    assert res_immediata["energia"] == 148.0
    assert res_immediata["espera"] == 3.0
    assert res_immediata["objectiu"] == 166.0

    # 5. Verificació de causalitat (s_i >= a_i) i política de reserva
    for tid, s_i in res_llindar["inicis"].items():
        a_i = next(t["a"] for t in tasques if t["id"] == tid)
        assert s_i >= a_i

    res_res = simular_online(nodes, tasques, M=2, w=6.0, politica="reserva", reserva=1)
    assert res_res["max_on_observat"] <= 2

    # 6. Verificació de l'heterogeneïtat: amb dos nodes en repòs, la tasca va al de menor consum
    nodes_het = {
        "X": {"id": "X", "P_busy": 10.0, "P_idle": 5.0, "P_off": 0.0, "E_on": 15.0, "tau": 1.0, "sigma": "idle", "job": None, "f": None, "r": 0.0},
        "Y": {"id": "Y", "P_busy": 6.0, "P_idle": 3.0, "P_off": 0.0, "E_on": 9.0, "tau": 1.0, "sigma": "idle", "job": None, "f": None, "r": 0.0},
    }
    assert decidir_una_tasca(nodes_het, {"id": "H1", "a": 0.0, "p": 4.0}, t=0.0, M=2, w=6.0) == ("idle", "Y")
    res_het = simular_online(nodes_het, [{"id": "H1", "a": 0.0, "p": 4.0}], M=2, w=6.0, politica="immediata")
    assert res_het["energia_exec"] == 6.0 * 4.0

    print("[OK] Totes les proves de verificació han passat correctament.")


def executar_analisi_exemple() -> None:
    """Mostra la traça, el desglossament per node i la comparació de l'exemple del PDF."""
    nodes = _nodes_exemple()
    tasques = _tasques_exemple()

    print("\n" + "=" * 70)
    print("AVALUACIÓ 1: Exemple numèric de l'Informe Inicial (Secció 6)")
    print("=" * 70)

    res_llindar = simular_online(
        nodes, tasques, M=2, w=6.0, politica="llindar", verbose=True, registrar_intervals=True
    )
    print("\nTraça d'esdeveniments (llindar T_k = 3):")
    for linia in res_llindar["trace"]:
        print(" ", linia)

    print("\nDesglossament per node (llindar T_k = 3):")
    print(taula_per_node(res_llindar).to_string(index=False))

    estrategies = [
        ("Llindar (T_k=3)", "llindar", 0),
        ("Apagada immediata", "immediata", 0),
        ("No apagar mai", "mai", 0),
        ("Reserva (R=1)", "reserva", 1),
    ]
    df_comp, _ = comparar_estrategies(nodes, tasques, M=2, w=6.0, estrategies=estrategies)
    print("\nComparació d'estratègies sobre l'exemple numèric:")
    print(df_comp.round(2).to_string(index=False))
    print("\nInterpretació:")
    for linia in resum_interpretacio(df_comp):
        print(" ", linia)

    try:
        from grafics import DEFAULT_FIGURES_PATH, generar_figures_exemple
    except ImportError:
        return
    generar_figures_exemple(nodes, res_llindar, df_comp, carpeta=DEFAULT_FIGURES_PATH)


def executar_analisi_pm100() -> None:
    """Executa l'avaluació comparativa i l'anàlisi de sensibilitat de w sobre PM100."""
    ruta = DEFAULT_DATASET_PATH
    if not ruta.exists():
        print("\n[Avís] No s'ha trobat dataset/job_table.parquet; s'omet l'avaluació PM100.")
        return

    tasques, df = carregar_dades_pm100(ruta, limit=300, max_run_time=1800)
    stats = resum_dades(df)
    perfils = perfils_nodes_pm100(ruta, min_tasques=50)
    nodes = construir_nodes_pm100_heterogenis(perfils, n_nodes=12, factor_idle=0.35, tau=60.0, factor_e_on=40.0)
    M = 10
    w_ref = 300.0

    print("\n" + "=" * 70)
    print("AVALUACIÓ 2: Conjunt de dades real PM100 (tasques d'un sol node, nodes heterogenis)")
    print("=" * 70)
    print(
        f"Resum dades: {int(stats['n_tasques'])} tasques | "
        f"horitzó={stats['horitzo_arribades_s']/3600:.2f} h | "
        f"durada mediana={stats['durada_mediana_s']:.1f} s"
    )
    print(
        f"Referència original PM100 (execució observada): "
        f"energia={stats['energia_exec_obs_MJ']:.2f} MJ, "
        f"espera mitjana observada={stats['espera_orig_mitjana_s']:.1f} s"
    )

    print(
        f"\nNodes simulats: {len(nodes)} nodes reals de PM100 triats per quantils de P_busy "
        f"(d'entre {len(perfils)} nodes amb >= 50 tasques):"
    )
    df_nodes = pd.DataFrame(
        [
            {
                "node": k,
                "P_busy_W": n["P_busy"],
                "P_idle_W": n["P_idle"],
                "E_on_J": n["E_on"],
                "tau_s": n["tau"],
                "T_k_s": llindar_apagada({**n, "id": k}, "llindar"),
                "estat_inicial": n["sigma"],
            }
            for k, n in nodes.items()
        ]
    )
    print(df_nodes.round(1).to_string(index=False))

    estrategies = [
        ("Llindar equilibri", "llindar", 0),
        ("Apagada immediata", "immediata", 0),
        ("No apagar mai", "mai", 0),
        ("Reserva (R=2)", "reserva", 2),
    ]
    df_comp, resultats = comparar_estrategies(nodes, tasques, M=M, w=w_ref, estrategies=estrategies)

    cols_vista = [
        "estrategia",
        "E_exec",
        "E_repos",
        "E_arr",
        "E_total",
        "arrencades",
        "espera_mitjana",
        "objectiu",
        "estalvi_vs_mai_%",
    ]
    df_vista = df_comp[cols_vista].copy()
    for c in ["E_exec", "E_repos", "E_arr", "E_total", "objectiu"]:
        df_vista[c] = df_vista[c] / 1e6  # expressat en MJ / 1e6

    print(f"\nComparació d'estratègies sobre PM100 (M={M}, w={w_ref:g}; energies en MJ):")
    print(df_vista.round(3).to_string(index=False))
    print("\nInterpretació:")
    for linia in resum_interpretacio(df_comp, unitat_energia="J", unitat_temps="s"):
        print(" ", linia)

    valors_w = [50.0, 300.0, 1000.0]
    df_sens = estudiar_sensibilitat_w(nodes, tasques, M=M, valors_w=valors_w, estrategies=estrategies)
    df_sens["E_MJ"] = df_sens["E_total"] / 1e6
    df_sens["obj_1e6"] = df_sens["objectiu"] / 1e6
    print("\nAnàlisi de sensibilitat del paràmetre w:")
    print(
        df_sens[["w", "estrategia", "E_MJ", "espera_mitjana", "obj_1e6"]]
        .round(3)
        .to_string(index=False)
    )

    # Comparació heterogeni vs homogeni (mateixa potència mitjana)
    nodes_hom = homogeneitzar_nodes(nodes)
    df_hh = comparar_heterogeni_homogeni(nodes, nodes_hom, tasques, M=M, w=w_ref, estrategies=estrategies)
    df_hh_J = df_hh.copy()
    for c in ["E_exec_het", "E_exec_hom", "E_total_het", "E_total_hom", "objectiu_het", "objectiu_hom"]:
        df_hh[c] = df_hh[c] / 1e6
    n0 = next(iter(nodes_hom.values()))
    print(
        f"\nComparació nodes heterogenis vs homogenis (homogeni: P_busy={n0['P_busy']:.1f} W, "
        f"P_idle={n0['P_idle']:.1f} W, E_on={n0['E_on']:.1f} J; energies en MJ, objectiu / 1e6):"
    )
    print(df_hh.round(3).to_string(index=False))

    # Sensibilitat als paràmetres no observats a PM100
    base = {"factor_idle": 0.35, "factor_e_on": 40.0, "tau": 60.0}
    variacions = {
        "factor_idle": [0.2, 0.35, 0.5],
        "factor_e_on": [20.0, 40.0, 80.0],
        "tau": [30.0, 60.0, 120.0],
    }
    df_par = estudiar_sensibilitat_parametres(
        perfils, tasques, M=M, w=w_ref, estrategies=estrategies, base=base, variacions=variacions
    )
    df_par["E_MJ"] = df_par["E_total"] / 1e6
    df_par["obj_1e6"] = df_par["objectiu"] / 1e6
    print(
        "\nAnàlisi de sensibilitat dels paràmetres estimats "
        "(base: factor_idle=0.35, factor_e_on=40 s, tau=60 s; * = millor objectiu):"
    )
    df_par["millor"] = df_par["millor_objectiu"].map({True: "*", False: ""})
    print(
        df_par[["parametre", "valor", "T_k_s", "estrategia", "E_MJ", "espera_mitjana", "obj_1e6", "estalvi_vs_mai_%", "millor"]]
        .round(2)
        .to_string(index=False)
    )

    # Figures per a l'informe (requereix matplotlib)
    try:
        from grafics import DEFAULT_FIGURES_PATH, generar_figures_pm100
    except ImportError:
        print("\n[Avís] No s'ha trobat matplotlib; no es generen les figures (pip install -r requirements.txt).")
        return
    resultats_ocupacio = {k: resultats[k] for k in ["Llindar equilibri", "Apagada immediata", "No apagar mai"]}
    rutes = generar_figures_pm100(
        df_comp, resultats_ocupacio, df_sens, df_hh_J, df_par, nodes, M=M, carpeta=DEFAULT_FIGURES_PATH
    )
    print(f"\nFigures desades a {DEFAULT_FIGURES_PATH}:")
    for r in rutes:
        print("  -", r.name)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    executar_proves()
    executar_analisi_exemple()
    executar_analisi_pm100()
