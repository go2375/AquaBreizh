"""
AquaBreizh - Extraction du taux d'artificialisation communal.

Statut : variable TESTÉE PAR ABLATION dans le benchmark (avec et sans).
Le taux d'artificialisation ne change pas dans le temps (une valeur par
commune et par millésime) : il ne peut pas expliquer les variations d'une
station d'une semaine à l'autre, mais il peut aider un modèle global à
distinguer les stations entre elles. On le garde seulement si le benchmark
montre un gain mesuré (voir docs/decisions.md).

Source :
SDES - Répartition des superficies en 5 postes d'occupation des sols
(métropole) - CORINE Land Cover.

Le fichier statistique fournit, pour chaque commune, la surface de :
territoires artificialisés (CLC_1), agricoles (CLC_2), forêts et milieux
semi-naturels (CLC_3), zones humides (CLC_4), surfaces en eau (CLC_5).

Taux d'artificialisation = CLC_1 / (CLC_1 + CLC_2 + CLC_3 + CLC_4 + CLC_5)

Sortie : data/processed/artificialisation_bretagne.parquet
"""

import json
import logging
from pathlib import Path

import pandas as pd

journal = logging.getLogger("aquabreizh.artificialisation")


# ============================================================
# 1. PARAMÈTRES (à adapter ici, et nulle part ailleurs)
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]

FICHIER_STATIONS = RACINE_PROJET / "data" / "raw" / "piezometrie" / "stations" / "stations_bretagne.json"

# Nom EXACT du fichier SDES : le résultat ne dépend plus de l'ordre des fichiers du dossier.
FICHIER_CLC = RACINE_PROJET / "data" / "raw" / "land_cover" / "clc_etat_com_n1.csv"

FICHIER_SORTIE = RACINE_PROJET / "data" / "processed" / "artificialisation_bretagne.parquet"

# Le fichier SDES commence par 3 lignes de description avant l'en-tête des colonnes.
LIGNES_DESCRIPTION_CLC = 3

DEPARTEMENTS_BRETAGNE = {"22", "29", "35", "56"}

# Correspondance entre nos noms et les colonnes du fichier SDES.
COLONNES_CLC = {
    "insee": "NUM_COM",
    "annee": "ANNEE",
    "artificialise": "CLC_1",
    "agricole": "CLC_2",
    "foret": "CLC_3",
    "zones_humides": "CLC_4",
    "eau": "CLC_5",
}
POSTES_SURFACE = ["artificialise", "agricole", "foret", "zones_humides", "eau"]


# ============================================================
# 2. LECTURE ET VÉRIFICATION DU FICHIER CLC
# ============================================================

def charger_clc(chemin: Path = FICHIER_CLC) -> pd.DataFrame:
    """Lit le fichier SDES et vérifie qu'il contient les colonnes attendues."""
    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier CLC introuvable : {chemin}\n"
            "Placez le fichier du SDES dans data/raw/land_cover/ "
            "et indiquez son nom dans FICHIER_CLC."
        )
    tableau = pd.read_csv(chemin, sep=";", encoding="utf-8", skiprows=LIGNES_DESCRIPTION_CLC, low_memory=False)
    verifier_colonnes(tableau)
    journal.info("Fichier CLC lu : %s (%d communes)", chemin.name, len(tableau))
    return tableau


def verifier_colonnes(tableau: pd.DataFrame) -> None:
    """Arrête le programme avec un message clair s'il manque une colonne."""
    manquantes = [col for col in COLONNES_CLC.values() if col not in tableau.columns]
    if manquantes:
        raise ValueError(
            f"Colonnes absentes du fichier CLC : {manquantes}\n"
            f"Colonnes disponibles : {list(tableau.columns)}"
        )


# ============================================================
# 3. CALCUL DU TAUX D'ARTIFICIALISATION
# ============================================================

def normaliser_code_insee(codes: pd.Series) -> pd.Series:
    """Écrit chaque code commune sur 5 caractères (par exemple 29019, 01004)."""
    return codes.astype(str).str.strip().str.zfill(5)


def calculer_taux(clc: pd.DataFrame) -> pd.DataFrame:
    """Calcule le taux d'artificialisation de chaque commune et de chaque millésime.

    Sortie : colonnes code_insee, annee_clc, taux_artificialisation.
    Une commune dont la surface totale est nulle ou inconnue reçoit un taux vide.
    """
    tableau = clc.copy()  # on ne modifie jamais le tableau reçu
    colonnes_surface = [COLONNES_CLC[poste] for poste in POSTES_SURFACE]
    for colonne in colonnes_surface:
        tableau[colonne] = pd.to_numeric(tableau[colonne], errors="coerce")

    surface_totale = tableau[colonnes_surface].sum(axis=1, min_count=1)
    surface_totale = surface_totale.where(surface_totale > 0)  # évite la division par zéro

    resultat = pd.DataFrame({
        "code_insee": normaliser_code_insee(tableau[COLONNES_CLC["insee"]]),
        "annee_clc": pd.to_numeric(tableau[COLONNES_CLC["annee"]], errors="coerce"),
        "taux_artificialisation": tableau[COLONNES_CLC["artificialise"]] / surface_totale,
    })

    invalides = ((resultat["taux_artificialisation"] < 0) | (resultat["taux_artificialisation"] > 1)).sum()
    if invalides:
        journal.warning("%d taux d'artificialisation hors de l'intervalle [0, 1]", invalides)
    return resultat


def garder_dernier_millesime(taux: pd.DataFrame) -> pd.DataFrame:
    """Garde, pour chaque commune, le millésime CORINE Land Cover le plus récent."""
    return (
        taux.dropna(subset=["code_insee", "annee_clc"])
        .sort_values(["code_insee", "annee_clc"])
        .drop_duplicates(subset="code_insee", keep="last")
    )


def filtrer_bretagne(taux: pd.DataFrame) -> pd.DataFrame:
    """Garde les communes des quatre départements bretons."""
    return taux[taux["code_insee"].str[:2].isin(DEPARTEMENTS_BRETAGNE)].copy()


# ============================================================
# 4. LECTURE DES STATIONS
# ============================================================

def charger_stations(chemin: Path = FICHIER_STATIONS) -> pd.DataFrame:
    """Lit les stations et repère la colonne du code commune INSEE.

    Sortie : colonnes code_bss, code_insee.
    """
    with open(chemin, encoding="utf-8") as fichier:
        stations = pd.DataFrame(json.load(fichier)["data"])

    colonne_insee = next(
        (col for col in stations.columns if "commune" in col.lower() and "insee" in col.lower()),
        None,
    )
    if colonne_insee is None:
        raise ValueError(
            "Colonne du code commune INSEE introuvable dans le fichier des stations.\n"
            f"Colonnes disponibles : {list(stations.columns)}"
        )
    journal.info("Colonne INSEE des stations : %s", colonne_insee)

    return pd.DataFrame({
        "code_bss": stations["code_bss"],
        "code_insee": normaliser_code_insee(stations[colonne_insee]),
    })


# ============================================================
# 5. PROGRAMME PRINCIPAL
# ============================================================

def associer_taux_aux_stations(stations: pd.DataFrame, taux: pd.DataFrame) -> pd.DataFrame:
    """Ajoute à chaque station le taux de sa commune, et signale les stations sans taux."""
    resultat = stations.merge(taux, on="code_insee", how="left")
    sans_taux = resultat["taux_artificialisation"].isna().sum()
    journal.info("Stations : %d, avec taux : %d, sans taux : %d",
                 len(resultat), len(resultat) - sans_taux, sans_taux)
    if sans_taux:
        journal.warning("%d station(s) sans correspondance CLC", sans_taux)
    return resultat


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    taux = filtrer_bretagne(garder_dernier_millesime(calculer_taux(charger_clc())))
    journal.info("Communes bretonnes dans CLC : %d", len(taux))

    resultat = associer_taux_aux_stations(charger_stations(), taux)

    FICHIER_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    resultat.to_parquet(FICHIER_SORTIE, index=False)
    journal.info("Fichier créé : %s", FICHIER_SORTIE)


if __name__ == "__main__":
    main()