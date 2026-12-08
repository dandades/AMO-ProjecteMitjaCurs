"""
Mòdul de generació de figures per a l'informe (avaluació sobre PM100).

Totes les funcions reben resultats ja calculats (DataFrames o diccionaris de
`simular_online`) i desen una figura PNG a la ruta indicada.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # sense finestra: només es desen fitxers

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DEFAULT_FIGURES_PATH = Path(__file__).resolve().parent.parent / "figures"

# Paleta categòrica validada (ordre fix: l'ordre garanteix la separació per a daltonisme)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARCADORS = ["o", "s", "^", "D"]
TINTA = "#191919"
TINTA_SEC = "#666666"
GRAELLA = "#e7e7e7"
EIX = "#c2c2c2"
SUPERFICIE = "#ffffff"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": TINTA,
        "axes.edgecolor": EIX,
        "axes.labelcolor": TINTA_SEC,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRAELLA,
        "grid.linewidth": 0.8,
        "xtick.color": TINTA_SEC,
        "ytick.color": TINTA_SEC,
        "legend.frameon": False,
        "legend.labelcolor": TINTA_SEC,
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _color_estrategia(estrategies: list[str]) -> dict[str, str]:
    """Assigna a cada estratègia un color fix segons el seu ordre (mai per rànquing)."""
    return {e: COLORS[i % len(COLORS)] for i, e in enumerate(estrategies)}


def _desar(fig: plt.Figure, ruta: Path) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def _titol(fig: plt.Figure, titol: str, subtitol: str) -> None:
    fig.text(0.01, 1.0, titol, fontsize=13, fontweight="bold", color=TINTA, va="bottom", ha="left")
    fig.text(0.01, 0.985, subtitol, fontsize=9.5, color=TINTA_SEC, va="top", ha="left")


def figura_energia_per_estrategia(df_comp: pd.DataFrame, ruta: Path) -> Path:
    """Barres apilades horitzontals: energia d'execució, repòs i arrencades per estratègia (MJ)."""
    components = [("E_exec", "Execució"), ("E_repos", "Repòs"), ("E_arr", "Arrencades")]
    df = df_comp.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    esquerra = np.zeros(len(df))
    for i, (col, nom) in enumerate(components):
        valors = df[col].to_numpy() / 1e6
        ax.barh(y, valors, left=esquerra, height=0.5, color=COLORS[i], label=nom,
                edgecolor=SUPERFICIE, linewidth=1.5)
        esquerra += valors
    for yi, total in zip(y, esquerra):
        ax.text(total + esquerra.max() * 0.01, yi, f"{total:.1f} MJ", va="center", color=TINTA, fontsize=9)

    ax.set_yticks(y, df["estrategia"])
    ax.tick_params(axis="y", length=0, labelcolor=TINTA)
    ax.set_xlabel("Energia total (MJ)")
    ax.set_xlim(0, esquerra.max() * 1.12)
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    _titol(fig, "Energia consumida per estratègia d'apagada",
           "PM100, 300 tasques, 12 nodes heterogenis, M = 10, w = 300")
    return _desar(fig, ruta)


def figura_compromis_w(df_sens: pd.DataFrame, ruta: Path) -> Path:
    """Petits múltiples: energia total i espera mitjana de cada estratègia en funció de w."""
    estrategies = list(dict.fromkeys(df_sens["estrategia"]))
    colors = _color_estrategia(estrategies)
    valors_w = sorted(df_sens["w"].unique())
    posicions = {w: i for i, w in enumerate(valors_w)}  # eix categòric: valors de w equiespaiats

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    panells = [(axs[0], "E_total", 1e6, "Energia total (MJ)"),
               (axs[1], "espera_mitjana", 1.0, "Espera mitjana per tasca (s)")]
    for ax, col, escala, etiqueta in panells:
        for i, est in enumerate(estrategies):
            d = df_sens[df_sens["estrategia"] == est].sort_values("w")
            ax.plot([posicions[w] for w in d["w"]], d[col] / escala, color=colors[est], linewidth=2,
                    marker=MARCADORS[i], markersize=7, markeredgecolor=SUPERFICIE,
                    markeredgewidth=1.5, label=est)
        ax.set_xticks(range(len(valors_w)), [f"{w:g}" for w in valors_w])
        ax.set_xlabel("Penalització per segon d'espera, w")
        ax.set_title(etiqueta, fontsize=10, pad=6)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.3, len(valors_w) - 0.7)
    axs[0].legend(ncols=4, loc="lower left", bbox_to_anchor=(0.0, 1.10))
    _titol(fig, "Efecte de la penalització d'espera w",
           "Un w més gran redueix molt l'espera, mentre que l'energia gairebé no canvia. Més baix és millor en tots dos panells")
    fig.subplots_adjust(top=0.76, wspace=0.22)
    return _desar(fig, ruta)


def figura_heterogeni_homogeni(df_hh: pd.DataFrame, ruta: Path) -> Path:
    """Barres agrupades: energia total amb nodes heterogenis i homogenis per estratègia (MJ)."""
    df = df_hh.reset_index(drop=True)
    x = np.arange(len(df))
    amplada = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    series = [("E_total_het", "Heterogenis (12 nodes reals)", -amplada / 2 - 0.01),
              ("E_total_hom", "Homogenis (paràmetres mitjans)", amplada / 2 + 0.01)]
    for i, (col, nom, despl) in enumerate(series):
        valors = df[col].to_numpy() / 1e6
        ax.bar(x + despl, valors, width=amplada, color=COLORS[i], label=nom)
        for xi, v in zip(x + despl, valors):
            ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=TINTA)
    for xi, var in zip(x, df["var_E_total_%"]):
        ax.text(xi, -0.10, f"{var:+.1f} %", transform=ax.get_xaxis_transform(), ha="center",
                fontsize=9, color=TINTA_SEC)

    ax.set_xticks(x, df["estrategia"])
    ax.tick_params(axis="x", length=0, labelcolor=TINTA)
    ax.set_ylabel("Energia total (MJ)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    _titol(fig, "Nodes heterogenis vs homogenis amb la mateixa potència mitjana",
           "Sota cada grup: variació de l'energia dels heterogenis respecte dels homogenis")
    fig.subplots_adjust(top=0.84, bottom=0.16)
    return _desar(fig, ruta)


def figura_sensibilitat_parametres(df_par: pd.DataFrame, ruta: Path) -> Path:
    """Petits múltiples: valor objectiu de cada estratègia en variar cada paràmetre estimat."""
    noms = {
        "factor_idle": ("P_idle / P_busy", "{:g}"),
        "factor_e_on": ("E_on / P_busy (s)", "{:g}"),
        "tau": ("τ, temps d'arrencada (s)", "{:g}"),
    }
    parametres = list(dict.fromkeys(df_par["parametre"]))
    estrategies = list(dict.fromkeys(df_par["estrategia"]))
    colors = _color_estrategia(estrategies)

    fig, axs = plt.subplots(1, len(parametres), figsize=(11, 3.9), sharey=True)
    for ax, par in zip(np.atleast_1d(axs), parametres):
        d_par = df_par[df_par["parametre"] == par]
        for i, est in enumerate(estrategies):
            d = d_par[d_par["estrategia"] == est].sort_values("valor")
            ax.plot(d["valor"], d["objectiu"] / 1e6, color=colors[est], linewidth=2,
                    marker=MARCADORS[i], markersize=7, markeredgecolor=SUPERFICIE,
                    markeredgewidth=1.5, label=est)
        etiqueta, fmt = noms.get(par, (par, "{:g}"))
        valors = sorted(d_par["valor"].unique())
        ax.set_xticks(valors, [fmt.format(v) for v in valors])
        ax.set_xlabel(etiqueta)
        ax.set_ylim(bottom=0)
    np.atleast_1d(axs)[0].set_ylabel("Valor objectiu (×10⁶)")
    np.atleast_1d(axs)[0].legend(ncols=4, loc="lower left", bbox_to_anchor=(0.0, 1.02))
    _titol(fig, "Sensibilitat als paràmetres no observats a PM100",
           "Es varia un paràmetre cada vegada; la resta es manté al valor base (0,35 · 40 s · 60 s). Més baix és millor")
    fig.subplots_adjust(top=0.80, wspace=0.08)
    return _desar(fig, ruta)


def _serie_ocupacio(resultat: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(resultat["ocupacio"], columns=["t", "busy", "idle", "booting", "cua"])
    return df.groupby("t", as_index=False).last()  # estat final després de cada instant


def figura_ocupacio(resultats: dict[str, dict[str, Any]], ruta: Path, M: int | None = None) -> Path:
    """Petits múltiples: nodes ocupats, en repòs i arrencant al llarg del temps per estratègia."""
    estats = [("busy", "Ocupats"), ("idle", "En repòs"), ("booting", "Arrencant")]
    noms = list(resultats)

    fig, axs = plt.subplots(len(noms), 1, figsize=(10, 1.9 * len(noms) + 0.8), sharex=True, sharey=True)
    for ax, nom in zip(np.atleast_1d(axs), noms):
        df = _serie_ocupacio(resultats[nom])
        hores = df["t"].to_numpy() / 3600
        apilat = np.vstack([df[c].to_numpy() for c, _ in estats])
        ax.stackplot(hores, apilat, step="post", colors=COLORS[: len(estats)],
                     labels=[n for _, n in estats], linewidth=0)
        if M is not None:
            ax.axhline(M, color=TINTA_SEC, linewidth=1)
            ax.text(0, M, f"M = {M}", va="bottom", ha="left", fontsize=8.5, color=TINTA_SEC,
                    transform=ax.get_yaxis_transform())
        ax.set_title(nom, fontsize=10, pad=4)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Nodes")
    eixos = np.atleast_1d(axs)
    eixos[-1].set_xlabel("Temps des de la primera arribada (h)")
    eixos[0].set_ylim(0, (M or 0) + 1.5)
    eixos[0].legend(ncols=3, loc="lower right", bbox_to_anchor=(1.0, 1.15))
    _titol(fig, "Estat dels nodes al llarg del temps",
           "Nombre de nodes ocupats, en repòs i arrencant (la resta estan apagats)")
    fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight(), hspace=0.35)
    return _desar(fig, ruta)


def figura_us_per_node(resultat: dict[str, Any], nodes: dict[str, dict[str, Any]], ruta: Path) -> Path:
    """Barres: hores d'execució de cada node, ordenats per P_busy (mostra on envia el model les tasques)."""
    ordre = sorted(nodes, key=lambda k: nodes[k]["P_busy"])
    hores = np.array([resultat["T_busy"][k] / 3600 for k in ordre])
    etiquetes = [f"{k}\n{nodes[k]['P_busy']:.0f} W" for k in ordre]
    x = np.arange(len(ordre))

    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.bar(x, hores, width=0.6, color=COLORS[0])
    for xi, h in zip(x, hores):
        ax.text(xi, h, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color=TINTA)
    ax.set_xticks(x, etiquetes, fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Temps executant tasques (h)")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Node (ordenats de menor a major P_busy)")
    _titol(fig, f"Ús de cada node amb l'estratègia «{resultat.get('nom', resultat['politica'])}»",
           "El model prioritza els nodes que consumeixen menys en execució")
    fig.subplots_adjust(top=0.86)
    return _desar(fig, ruta)


def generar_figures_pm100(
    df_comp: pd.DataFrame,
    resultats: dict[str, dict[str, Any]],
    df_sens: pd.DataFrame,
    df_hh: pd.DataFrame,
    df_par: pd.DataFrame,
    nodes: dict[str, dict[str, Any]],
    M: int,
    carpeta: Path = DEFAULT_FIGURES_PATH,
) -> list[Path]:
    """Genera totes les figures de l'avaluació sobre PM100 a `carpeta`."""
    carpeta = Path(carpeta)
    primera = next(iter(resultats))
    res_primera = {**resultats[primera], "nom": primera}
    return [
        figura_energia_per_estrategia(df_comp, carpeta / "fig1_energia_per_estrategia.png"),
        figura_compromis_w(df_sens, carpeta / "fig2_sensibilitat_w.png"),
        figura_heterogeni_homogeni(df_hh, carpeta / "fig3_heterogeni_vs_homogeni.png"),
        figura_sensibilitat_parametres(df_par, carpeta / "fig4_sensibilitat_parametres.png"),
        figura_ocupacio(resultats, carpeta / "fig5_ocupacio_nodes.png", M=M),
        figura_us_per_node(res_primera, nodes, carpeta / "fig6_us_per_node.png"),
    ]


# --------------------------------------------------------------------------
# Figures de l'exemple numèric (secció d'avaluació de l'informe)
# --------------------------------------------------------------------------

def figura_llindar_exemple(P_idle: float, E_on: float, ruta: Path, t_max: float | None = None) -> Path:
    """Energia acumulada en repòs vs cost d'una arrencada: el creuament és el llindar T_k."""
    T_k = E_on / P_idle
    t_max = t_max or 2 * T_k
    t = np.linspace(0, t_max, 200)

    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.plot(t, P_idle * t, color=COLORS[0], linewidth=2, label=r"Mantenir en repòs  ($P^{idle}\,t$)")
    ax.plot(t, np.full_like(t, E_on), color=COLORS[1], linewidth=2, label="Cost d'arrencada  ($E^{on}$)")
    ax.axvline(T_k, color=TINTA_SEC, linewidth=1)
    ax.plot([T_k], [E_on], "o", color=TINTA, markersize=7, markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
    ax.annotate(f"$T_k = E^{{on}}/P^{{idle}} = {T_k:g}$", (T_k, E_on), textcoords="offset points",
                xytext=(8, -18), fontsize=9, color=TINTA)
    ax.set_xlabel("Temps en repòs")
    ax.set_ylabel("Energia")
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, P_idle * t_max * 1.05)
    ax.legend(loc="upper left")
    return _desar(fig, ruta)


def figura_gantt_exemple(resultat: dict[str, Any], ruta: Path) -> Path:
    """Diagrama temporal de l'estat de cada node i de les tasques que executa."""
    colors_estat = {"busy": COLORS[0], "idle": "#b6d5f8", "booting": COLORS[3], "off": "#efefef"}
    noms_estat = {"busy": "Ocupat", "idle": "En repòs", "booting": "Arrencant", "off": "Apagat"}
    nodes = list(dict.fromkeys(iv[0] for iv in resultat["intervals"]))
    y = {k: i for i, k in enumerate(reversed(sorted(nodes)))}

    fig, ax = plt.subplots(figsize=(9, 0.75 * len(nodes) + 1.2))
    for k, t0, t1, estat, tasca in resultat["intervals"]:
        ax.barh(y[k], t1 - t0, left=t0, height=0.55, color=colors_estat[estat],
                edgecolor=SUPERFICIE, linewidth=1.5)
        if estat == "busy" and tasca is not None:
            ax.text((t0 + t1) / 2, y[k], str(tasca), ha="center", va="center", color="#ffffff",
                    fontsize=9, fontweight="bold")
    ax.set_yticks(list(y.values()), [f"Node {k}" for k in y])
    ax.tick_params(axis="y", length=0, labelcolor=TINTA)
    fi = max(iv[2] for iv in resultat["intervals"])
    ax.set_xticks(np.arange(0, fi + 1, 1))
    ax.set_xlim(0, fi)
    ax.set_xlabel("Temps (unitats)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors_estat[e]) for e in noms_estat]
    ax.legend(handles, list(noms_estat.values()), ncols=4, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    return _desar(fig, ruta)


def figura_objectiu_exemple(df_comp: pd.DataFrame, ruta: Path) -> Path:
    """Barres apilades del valor objectiu (energia + penalització d'espera) per estratègia."""
    df = df_comp.reset_index(drop=True)
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(x, df["E_total"], width=0.45, color=COLORS[0], label="Energia")
    ax.bar(x, df["penal_espera"], bottom=df["E_total"], width=0.45, color=COLORS[1],
           label="Penalització per espera", edgecolor=SUPERFICIE, linewidth=1.5)
    for xi, v in zip(x, df["objectiu"]):
        ax.text(xi, v, f"{v:g}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TINTA)
    etiquetes = [e.replace("T_k", "$T_k$") for e in df["estrategia"]]
    ax.set_xticks(x, etiquetes)
    ax.tick_params(axis="x", length=0, labelcolor=TINTA)
    ax.set_ylabel("Valor de la funció objectiu")
    ax.set_ylim(0, df["objectiu"].max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    return _desar(fig, ruta)


def generar_figures_exemple(
    nodes: dict[str, dict[str, Any]],
    resultat_llindar: dict[str, Any],
    df_comp: pd.DataFrame,
    carpeta: Path = DEFAULT_FIGURES_PATH,
) -> list[Path]:
    """Genera les figures de l'exemple numèric a `carpeta`."""
    carpeta = Path(carpeta)
    node_ref = next(iter(nodes.values()))
    return [
        figura_llindar_exemple(node_ref["P_idle"], node_ref["E_on"], carpeta / "ex1_llindar_apagada.png"),
        figura_gantt_exemple(resultat_llindar, carpeta / "ex2_diagrama_temporal.png"),
        figura_objectiu_exemple(df_comp, carpeta / "ex3_comparacio_estrategies.png"),
    ]
