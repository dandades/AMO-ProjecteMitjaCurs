"""
Motor de simulació online basat en esdeveniments (Seccions 4, 5.1 i 5.4).
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Any

from decisio import (
    decidir_assignacio_simultania,
    decidir_una_tasca,
    durada_tasca,
    llindar_apagada,
)


def simular_online(
    nodes_init: dict[str, dict[str, Any]],
    tasques: list[dict[str, Any]],
    M: int,
    w: float,
    politica: str = "llindar",
    reserva: int = 0,
    verbose: bool = False,
    registrar_intervals: bool = False,
) -> dict[str, Any]:
    """Executa la simulació online del centre de dades basada en esdeveniments.

    Retorna les mètriques globals i per node necessàries per a l'avaluació (Secció 4 i 6).
    Si `registrar_intervals` és cert, també retorna a `intervals` els trams
    (node, inici, fi, estat, tasca) de cada node, útils per dibuixar diagrames temporals.
    """
    nodes = {k: {**v, "id": k, "P_off": v.get("P_off", 0.0)} for k, v in nodes_init.items()}
    T_busy = {k: 0.0 for k in nodes}
    T_idle = {k: 0.0 for k in nodes}
    T_boot = {k: 0.0 for k in nodes}
    N_on = {k: 0 for k in nodes}
    E_busy = {k: 0.0 for k in nodes}
    E_idle = {k: 0.0 for k in nodes}
    E_boot = {k: 0.0 for k in nodes}
    E_off = {k: 0.0 for k in nodes}

    esperes: dict[Any, float] = {}
    inicis: dict[Any, float] = {}
    cua: deque[dict[str, Any]] = deque()
    trace: list[str] | None = [] if verbose else None
    t_anterior = 0.0
    max_on_observat = sum(n["sigma"] in ("busy", "idle", "booting") for n in nodes.values())
    max_cua_observada = 0
    ocupacio: list[tuple[float, int, int, int, int]] = []  # (t, busy, idle, booting, cua)
    intervals: list[list[Any]] = []  # [node, inici, fi, estat, tasca]

    def acumular_energia(t: float) -> None:
        nonlocal t_anterior
        dt = t - t_anterior
        if dt <= 0:
            return
        for k, n in nodes.items():
            if n["sigma"] == "busy":
                E_busy[k] += n["P_busy"] * dt
                T_busy[k] += dt
            elif n["sigma"] == "idle":
                E_idle[k] += n["P_idle"] * dt
                T_idle[k] += dt
            elif n["sigma"] == "booting":
                T_boot[k] += dt
            elif n["sigma"] == "off" and n["P_off"] > 0:
                E_off[k] += n["P_off"] * dt
            if registrar_intervals:
                tasca_id = n["job"]["id"] if n["job"] is not None else None
                ultim = next((iv for iv in reversed(intervals) if iv[0] == k), None)
                if ultim is not None and ultim[2] == t_anterior and ultim[3] == n["sigma"] and ultim[4] == tasca_id:
                    ultim[2] = t
                else:
                    intervals.append([k, t_anterior, t, n["sigma"], tasca_id])
        t_anterior = t

    events: list[tuple[float, int, int, str, Any]] = []
    seq = 0

    def push_event(t: float, prio: int, tipus: str, dades: Any) -> None:
        nonlocal seq
        heapq.heappush(events, (t, prio, seq, tipus, dades))
        seq += 1

    for tasca in tasques:
        push_event(tasca["a"], 3, "arribada", tasca)

    def assignar_immediat(node_id: str, tasca: dict[str, Any], t: float, etiqueta: str) -> None:
        n = nodes[node_id]
        dur = durada_tasca(n, tasca)
        n["sigma"] = "busy"
        n["job"] = tasca
        n["f"] = t + dur
        n["r"] = None
        inicis[tasca["id"]] = t
        esperes[tasca["id"]] = t - tasca["a"]
        push_event(t + dur, 1, "fi_tasca", node_id)
        if trace is not None:
            trace.append(f"t={t:g}: {tasca['id']} -> node {node_id} ({etiqueta}) [{t:g}, {t + dur:g}]")

    def iniciar_arrencada(node_id: str, tasca: dict[str, Any], t: float) -> None:
        n = nodes[node_id]
        n["sigma"] = "booting"
        n["job"] = tasca
        n["f"] = None
        n["r"] = None
        E_boot[node_id] += n["E_on"]
        N_on[node_id] += 1
        push_event(t + n["tau"], 0, "fi_arrencada", node_id)
        if trace is not None:
            trace.append(f"t={t:g}: arrencar node {node_id} per a {tasca['id']}")

    def processar_arribades(t: float) -> None:
        nonlocal cua
        if not cua:
            return
        if len(cua) == 1:
            tasca = cua[0]
            accio, node_id = decidir_una_tasca(nodes, tasca, t, M, w)
            if accio == "idle" and node_id is not None:
                cua.popleft()
                assignar_immediat(node_id, tasca, t, "en repòs")
            elif accio == "boot" and node_id is not None:
                cua.popleft()
                iniciar_arrencada(node_id, tasca, t)
            elif trace is not None:
                trace.append(f"t={t:g}: {tasca['id']} -> cua")
            return

        decisions = decidir_assignacio_simultania(nodes, list(cua), t, M, w)
        nova_cua: deque[dict[str, Any]] = deque()
        for tasca, accio, node_id in decisions:
            if accio == "idle" and node_id is not None:
                assignar_immediat(node_id, tasca, t, "en repòs")
            elif accio == "boot" and node_id is not None:
                iniciar_arrencada(node_id, tasca, t)
            else:
                nova_cua.append(tasca)
                if trace is not None:
                    trace.append(f"t={t:g}: {tasca['id']} -> cua")
        cua = nova_cua

    while events:
        t, _, _, tipus, dades = heapq.heappop(events)
        acumular_energia(t)

        if tipus == "arribada":
            cua.append(dades)
            while events and events[0][0] == t and events[0][3] == "arribada":
                _, _, _, _, altre = heapq.heappop(events)
                cua.append(altre)
            processar_arribades(t)

        elif tipus == "fi_arrencada":
            k = dades
            assignar_immediat(k, nodes[k]["job"], t, "arrencada completada")

        elif tipus == "fi_tasca":
            k = dades
            if cua:
                tasca = cua.popleft()  # criteri FIFO (Secció 5.4)
                assignar_immediat(k, tasca, t, "FIFO")
            else:
                T_k = llindar_apagada(nodes[k], politica)
                num_idle = sum(n["sigma"] == "idle" for n in nodes.values())
                if T_k == 0 and (politica != "reserva" or num_idle >= reserva):
                    nodes[k]["sigma"] = "off"
                    nodes[k]["job"] = None
                    nodes[k]["f"] = None
                    nodes[k]["r"] = None
                    if trace is not None:
                        trace.append(f"t={t:g}: {k} acaba tasca -> s'apaga immediatament")
                else:
                    nodes[k]["sigma"] = "idle"
                    nodes[k]["job"] = None
                    nodes[k]["f"] = None
                    nodes[k]["r"] = t
                    if T_k < float("inf"):
                        push_event(t + T_k, 2, "revisio_apagada", k)
                    if trace is not None:
                        trace.append(f"t={t:g}: {k} acaba tasca -> en repòs (revisió a t={t + T_k:g})")

        elif tipus == "revisio_apagada":
            k = dades
            T_k = llindar_apagada(nodes[k], politica)
            num_idle = sum(n["sigma"] == "idle" for n in nodes.values())
            if (
                nodes[k]["sigma"] == "idle"
                and nodes[k]["r"] is not None
                and (t - nodes[k]["r"]) >= T_k - 1e-9
                and (politica != "reserva" or num_idle > reserva)
            ):
                nodes[k]["sigma"] = "off"
                nodes[k]["r"] = None
                if trace is not None:
                    trace.append(f"t={t:g}: revisió {k} -> s'apaga")

        n_on_actual = sum(n["sigma"] in ("busy", "idle", "booting") for n in nodes.values())
        max_on_observat = max(max_on_observat, n_on_actual)
        max_cua_observada = max(max_cua_observada, len(cua))
        estats = [n["sigma"] for n in nodes.values()]
        ocupacio.append((t, estats.count("busy"), estats.count("idle"), estats.count("booting"), len(cua)))

    energia_per_node = {k: E_busy[k] + E_idle[k] + E_boot[k] for k in nodes}
    energia_exec = sum(E_busy.values())
    energia_repos = sum(E_idle.values())
    energia_arr = sum(E_boot.values())
    energia_total = energia_exec + energia_repos + energia_arr
    espera_total = sum(esperes.values())
    penalitzacio_espera = w * espera_total

    return {
        "politica": politica,
        "w": w,
        "M": M,
        "horitzo_t": t_anterior,
        "energia": energia_total,
        "energia_exec": energia_exec,
        "energia_repos": energia_repos,
        "energia_arr": energia_arr,
        "espera": espera_total,
        "espera_mitjana": espera_total / len(tasques) if tasques else 0.0,
        "espera_max": max(esperes.values()) if esperes else 0.0,
        "penalitzacio_espera": penalitzacio_espera,
        "objectiu": energia_total + penalitzacio_espera,
        "T_busy": T_busy,
        "T_idle": T_idle,
        "T_boot": T_boot,
        "N_on": N_on,
        "energia_per_node": energia_per_node,
        "inicis": inicis,
        "esperes": esperes,
        "max_on_observat": max_on_observat,
        "max_cua_observada": max_cua_observada,
        "trace": trace or [],
        "ocupacio": ocupacio,
        "intervals": [tuple(iv) for iv in intervals],
    }
