# Programació de tasques eficients en centres de dades per a l'estalvi energètic

Projecte Final de Curs de l'assignatura **Ajust de Models d'Optimització (AMO)** — Grau en Enginyeria de Dades, **Universitat Autònoma de Barcelona (UAB)**, Curs 2026-27.

**Grup 7**

## Autors

| Nom i cognoms | NIU |
|---|---|
| Diogo Da Costa La Cabrita Teixeira | 1751533 |
| Saúl Marco Torres | 1752970 |
| Arnau Rosa Padrós | 1718293 |
| Daniel Sánchez Garay | 1745420 |

---

## Descripció del projecte

El projecte planteja i implementa un **model *online* basat en esdeveniments** per a l'assignació de tasques (*jobs*) i la gestió energètica de nodes en un centre de dades. L'objectiu és minimitzar el consum energètic total (execució, repòs i arrencades) penalitzant alhora el temps d'espera a la cua, sense conèixer les arribades futures.

El model s'avalua tant sobre un exemple numèric de referència com sobre dades reals del conjunt **PM100** (superordinador Marconi100), comparant diferents polítiques d'apagada:
- **Llindar d'equilibri** ($`T_k = E_k^{\text{on}} / (P_k^{\text{idle}} - P_k^{\text{off}})`$)
- **Apagada immediata** ($`T_k = 0`$)
- **No apagar mai** ($`T_k = \infty`$)
- **Reserva de nodes en repòs**

---

## Assumpcions per aplicar el model a PM100

El model matemàtic de l'informe inicial treballa amb un conjunt de **nodes heterogenis** $`k`$ (cadascun amb $`P_k^{\text{busy}}`$, $`P_k^{\text{idle}}`$, $`P_k^{\text{off}}`$, $`E_k^{\text{on}}`$ i $`\tau_k`$) i una seqüència de **tasques** $`i`$ que arriben en l'instant $`a_i`$ amb una durada $`p_i`$ i que es poden executar en qualsevol node. PM100 no conté directament tots aquests paràmetres. Per això, per construir una instància del model a partir del dataset s'han fet les assumpcions següents.

### Tasques

1. **Només tasques d'un sol node.** Es conserven les tasques amb `num_nodes_alloc == 1`, `run_time > 0`, temps d'enviament i d'inici definits i potència registrada. Així, cada tasca correspon a una única tasca $`i`$ del model, que ocupa un sol node.
2. **Subconjunt reduït.** Es prenen les **300 primeres tasques** per ordre d'arribada amb `run_time <= 1800 s`, perquè la simulació (que inclou un MILP en cada arribada simultània) sigui manejable.
3. **Arribada.** $`a_i`$ = `submit_time` − `submit_time` de la primera tasca, en segons.
4. **Durada independent del node.** $`p_i`$ = `run_time` observat. Se suposa que la tasca dura el mateix sigui quin sigui el node on s'executa: la heterogeneïtat dels nodes és **només de consum**, no de velocitat.
5. **Sense altres restriccions.** Es prescindeix dels límits de temps, prioritats, cues (QoS/partició) i requisits de CPU, GPU i memòria: qualsevol tasca es pot assignar a qualsevol node.

### Nodes

6. **Nodes reals.** Per a cada node físic de PM100 (columna `nodes`) s'estima $`P_k^{\text{busy}}`$ com la **mediana de la potència mitjana** (`node_power_consumption`) de totes les tasques d'un sol node que s'hi han executat. Només es consideren els nodes amb **almenys 50 tasques** (882 dels 936 nodes), perquè l'estimació sigui robusta.
7. **Selecció per quantils.** Se simulen **12 nodes** triats repartits uniformement entre els quantils de $`P_k^{\text{busy}}`$ (de ~518 W a ~1092 W), de manera que el conjunt representa tota la variabilitat de consum observada.
8. **La potència és una propietat del node.** En el model, executar la tasca $`i`$ al node $`k`$ consumeix $`e_{ik} = P_k^{\text{busy}} \cdot p_i`$. A PM100, però, la potència observada depèn tant del node com de la càrrega de la tasca; per tant, $`P_k^{\text{busy}}`$ barreja l'efecte del maquinari amb el de les tasques que hi han passat.
9. **Paràmetres no observats.** PM100 no registra el consum en repòs ni el cost d'arrencada. S'estimen proporcionalment al consum de cada node:
   - $`P_k^{\text{idle}} = 0{,}35 \cdot P_k^{\text{busy}}`$
   - $`E_k^{\text{on}} = 40\,\text{s} \cdot P_k^{\text{busy}}`$
   - $`P_k^{\text{off}} = 0`$
   - $`\tau_k = 60\,\text{s}`$ per a tots els nodes

   Conseqüència: el llindar d'equilibri $`T_k = E_k^{\text{on}} / (P_k^{\text{idle}} - P_k^{\text{off}}) \approx 114{,}3\,\text{s}`$ és el mateix per a tots els nodes, encara que el seu consum sigui diferent.

   Com que aquests valors són suposicions, `main.py` i la secció 7.3 del notebook en fan una **anàlisi de sensibilitat**: `factor_idle` ∈ {0,2; 0,35; 0,5}, `factor_e_on` ∈ {20; 40; 80} s i $`\tau`$ ∈ {30; 60; 120} s, variant-ne un cada vegada.
10. **Estat inicial.** A $`t = 0`$ el node de menor consum és en repòs i la resta són apagats.
11. **Capacitat.** Com a màxim $`M = 10`$ nodes encesos simultàniament (en execució, repòs o arrencada), i una penalització d'espera de referència $`w = 300`$ (també s'avaluen $`w = 50`$ i $`w = 1000`$).

### Unitats i referència

12. **Unitats.** Temps en segons, potència en watts i energia en joules (els resultats es mostren en MJ).
13. **Comparació amb el sistema real.** L'energia observada a PM100 es calcula com $`\text{potència mitjana} \times p_i`$ i l'espera observada com `start_time` − `submit_time`. Només són una referència orientativa: el sistema real tenia molts més nodes i altres tasques en execució, i no apagava nodes segons el model.

---

## Estructura del repositori

```text
Projecte/
├── .gitignore
├── README.md
├── requirements.txt
├── dataset/
│   └── job_table.parquet        # Conjunt de dades PM100 (no inclòs al control de versions)
├── documents/
│   ├── _AMO__Informe_Inicial.pdf
│   └── informe_final/
│       ├── informe_final.tex    # Informe final (LaTeX)
│       └── figures/             # Còpia de les figures per compilar l'informe
├── figures/                     # Figures de l'avaluació sobre PM100 (generades per main.py)
├── notebooks/
│   └── model_datacenter.ipynb   # Formulació matemàtica i exemple executable
└── scripts/
    ├── dades.py                 # Càrrega i preprocessament de PM100
    ├── decisio.py               # Regles d'assignació online (5.2, MILP 5.3 amb PuLP i 5.5)
    ├── simulador.py             # Motor de simulació basat en esdeveniments (5.1 i 5.4)
    ├── analisi.py               # Comparativa d'estratègies, heterogeni vs homogeni i sensibilitat (w i paràmetres estimats)
    ├── grafics.py               # Generació de les figures (matplotlib)
    └── main.py                  # Proves de verificació i execució de l'avaluació
```

---

## Requisits i instal·lació

1. Crea i activa un entorn virtual de Python:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Instal·la les dependències:

```powershell
pip install -r requirements.txt
```

3. *(Opcional per a l'avaluació amb dades reals)* Col·loca el fitxer `job_table.parquet` del dataset **PM100** dins la carpeta `dataset/`:
   - Referència: Antici, F., Seyedkazemi Ardebili, M., Bartolini, A. i Kiziltan, Z. (2023). *PM100: A Job Power Consumption Dataset of a Large-Scale HPC System (v3)*. Zenodo. https://doi.org/10.5281/zenodo.10127767

---

## Execució

Per executar les proves de verificació, la traça de l'exemple numèric i l'anàlisi sobre PM100:

```powershell
python scripts/main.py
```

Si `dataset/job_table.parquet` no és present, l'script executa igualment totes les proves unitàries i l'avaluació de l'exemple numèric de l'informe inicial.

L'execució completa tarda uns 2 minuts. En acabar, desa les figures de l'avaluació sobre PM100 a `figures/` (si `matplotlib` no està instal·lat, les omet i mostra un avís).

---

## Informe final

L'informe final és a `documents/informe_final/informe_final.tex`, i el PDF compilat és `informe_final.pdf` a la mateixa carpeta. Es pot compilar amb [Tectonic](https://tectonic-typesetting.github.io/) (des de `documents/informe_final/`, `tectonic -X compile informe_final.tex`), amb `pdflatex` (dues passades, per a la taula de continguts) o pujant la carpeta `informe_final/` a Overleaf. Si `main.py` regenera les figures, cal tornar-les a copiar a `documents/informe_final/figures/`. El logotip de la portada és opcional: si hi ha un fitxer `logo_uab.png` al costat del `.tex`, s'utilitza.

---

## Figures

| Fitxer | Què mostra |
|---|---|
| `ex1_llindar_apagada.png` | Exemple numèric: llindar d'apagada com a creuament entre l'energia de repòs i el cost d'arrencada |
| `ex2_diagrama_temporal.png` | Exemple numèric: estat de cada node i tasques executades al llarg del temps |
| `ex3_comparacio_estrategies.png` | Exemple numèric: valor objectiu de cada estratègia (energia + penalització d'espera) |
| `fig1_energia_per_estrategia.png` | Energia total de cada estratègia d'apagada, separada en execució, repòs i arrencades |
| `fig2_sensibilitat_w.png` | Energia total i espera mitjana de cada estratègia per a $`w`$ = 50, 300 i 1000 |
| `fig3_heterogeni_vs_homogeni.png` | Energia amb els 12 nodes heterogenis i amb 12 nodes homogenis de la mateixa potència mitjana |
| `fig4_sensibilitat_parametres.png` | Valor objectiu de cada estratègia en variar `factor_idle`, `factor_e_on` i $`\tau`$ |
| `fig5_ocupacio_nodes.png` | Nodes ocupats, en repòs i arrencant al llarg del temps per a tres estratègies |
| `fig6_us_per_node.png` | Hores d'execució de cada node, ordenats per $`P_k^{\text{busy}}`$ |
