"""
Mòdul de regles de decisió online (Seccions 5.2, 5.3 i 5.5).
"""

from __future__ import annotations

from typing import Any

import pulp


def cost_execucio(node: dict[str, Any], tasca: dict[str, Any]) -> float:
    """Calcula e_ik = P_k^busy * p_ik."""
    p_ik = tasca.get("p_per_node", {}).get(node["id"], tasca["p"])
    return float(node["P_busy"] * p_ik)


def durada_tasca(node: dict[str, Any], tasca: dict[str, Any]) -> float:
    """Retorna p_ik (o p_i si tots els nodes tenen el mateix rendiment)."""
    return float(tasca.get("p_per_node", {}).get(node["id"], tasca["p"]))


def llindar_apagada(node: dict[str, Any], politica: str) -> float:
    """Calcula el llindar T_k segons l'estratègia d'apagada (Secció 5.5)."""
    if politica == "immediata":
        return 0.0
    if politica == "mai":
        return float("inf")
    denom = node["P_idle"] - node.get("P_off", 0.0)
    if denom <= 0:
        raise ValueError(f"El node {node['id']} ha de complir P_idle > P_off.")
    return float(node["E_on"] / denom)


def decidir_una_tasca(
    nodes: dict[str, dict[str, Any]],
    tasca: dict[str, Any],
    t: float,
    M: int,
    w: float,
) -> tuple[str, str | None]:
    """Selecciona l'alternativa factible de menor cost (Secció 5.2).

    Retorna una tupla (accio, node_id) on accio in {'idle', 'boot', 'queue'}.
    """
    R_t = [k for k, n in nodes.items() if n["sigma"] == "idle"]
    O_t = [k for k, n in nodes.items() if n["sigma"] == "off"]
    busy_nodes = [k for k, n in nodes.items() if n["sigma"] == "busy"]
    n_on = sum(n["sigma"] in ("busy", "idle", "booting") for n in nodes.values())

    opcions: list[tuple[float, str, str | None]] = []
    for k in R_t:
        opcions.append((cost_execucio(nodes[k], tasca), "idle", k))

    if n_on < M:
        for k in O_t:
            n = nodes[k]
            cost = n["E_on"] + cost_execucio(n, tasca) + w * n["tau"]
            opcions.append((cost, "boot", k))

    if busy_nodes:
        k_star = min(busy_nodes, key=lambda k: nodes[k]["f"])
        c_queue = w * (nodes[k_star]["f"] - t) + cost_execucio(nodes[k_star], tasca)
        opcions.append((c_queue, "queue", None))

    if not opcions:
        return "queue", None

    _, accio, node_id = min(opcions, key=lambda item: item[0])
    return accio, node_id


def decidir_assignacio_simultania(
    nodes: dict[str, dict[str, Any]],
    tasques_pendents: list[dict[str, Any]],
    t: float,
    M: int,
    w: float,
) -> list[tuple[dict[str, Any], str, str | None]]:
    """Resol el problema MILP binari d'assignació simultània (Secció 5.3)."""
    R_t = [k for k, n in nodes.items() if n["sigma"] == "idle"]
    O_t = [k for k, n in nodes.items() if n["sigma"] == "off"]
    busy_nodes = [k for k, n in nodes.items() if n["sigma"] == "busy"]
    n_on = sum(n["sigma"] in ("busy", "idle", "booting") for n in nodes.values())
    avail = R_t + (O_t if n_on < M else [])

    if not avail:
        return [(tasca, "queue", None) for tasca in tasques_pendents]

    k_star = min(busy_nodes, key=lambda k: nodes[k]["f"]) if busy_nodes else None

    prob = pulp.LpProblem("Assignacio_Simultania_Online", pulp.LpMinimize)
    x = {
        (i, k): pulp.LpVariable(f"x_{i}_{k}", cat="Binary")
        for i in range(len(tasques_pendents))
        for k in avail
    }
    q = {i: pulp.LpVariable(f"q_{i}", cat="Binary") for i in range(len(tasques_pendents))}

    obj_terms = []
    for i, tasca in enumerate(tasques_pendents):
        for k in R_t:
            obj_terms.append(cost_execucio(nodes[k], tasca) * x[i, k])
        if n_on < M:
            for k in O_t:
                n = nodes[k]
                c_ik = n["E_on"] + cost_execucio(n, tasca) + w * n["tau"]
                obj_terms.append(c_ik * x[i, k])
        if k_star is not None:
            c_queue = w * (nodes[k_star]["f"] - t) + cost_execucio(nodes[k_star], tasca)
            obj_terms.append(c_queue * q[i])
        else:
            obj_terms.append(1e12 * q[i])

    prob += pulp.lpSum(obj_terms)
    for i in range(len(tasques_pendents)):
        prob += pulp.lpSum(x[i, k] for k in avail) + q[i] == 1
    for k in avail:
        prob += pulp.lpSum(x[i, k] for i in range(len(tasques_pendents))) <= 1
    if n_on < M:
        prob += n_on + pulp.lpSum(x[i, k] for i in range(len(tasques_pendents)) for k in O_t) <= M

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    decisions: list[tuple[dict[str, Any], str, str | None]] = []
    for i, tasca in enumerate(tasques_pendents):
        assignat = next((k for k in avail if pulp.value(x[i, k]) > 0.5), None)
        if assignat is None:
            decisions.append((tasca, "queue", None))
        elif nodes[assignat]["sigma"] == "idle":
            decisions.append((tasca, "idle", assignat))
        else:
            decisions.append((tasca, "boot", assignat))
    return decisions
