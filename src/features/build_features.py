"""
AquaBreizh - Construction des variables (features) et des cibles.

Entrée : data/interim/dataset_base.parquet (une ligne par station et par jour de calendrier)
Sortie : data/processed/features.parquet

LA RÈGLE QUI ÉVITE LES FUITES D'INFORMATION
-------------------------------------------
Chaque ligne datée t est une PRÉVISION FAITE LE JOUR t (la « date d'origine »).
- Toutes les variables n'utilisent que des valeurs connues au jour t ou avant :
  niveau_j7 = niveau d'il y a 7 jours, pluie_30j = pluie des 30 derniers jours, etc.
- Les cibles regardent vers le futur : cible_j30 = niveau observé 30 jours APRÈS t.
  Elles ne servent qu'à l'entraînement et à l'évaluation, jamais comme variables.
Le test tests/test_build_features.py le vérifie : si on modifie tout le futur,
les variables d'un jour ne changent pas.

Pour prévoir à J+30, on entraîne donc le modèle avec les variables du jour t
et la cible cible_j30 (ou la variation variation_j30). La persistance de
référence est simplement `niveau` (le niveau du jour t).

GROUPES DE VARIABLES (pour l'ablation du benchmark)
---------------------------------------------------
Voir GROUPES_VARIABLES en bas de la partie 1 : le benchmark ajoute ou retire
un groupe entier pour mesurer ce qu'il apporte.

STATIONS EXCLUES
---------------
Les stations écartées par l'EDA (STATIONS_EXCLUES, avec leur raison) sont retirées
ici, et seulement ici : dataset_base.parquet les garde, features.parquet non.
Le benchmark, le modèle et l'application lisent features.parquet.

Ce qui n'est PAS calculé ici, volontairement : les normales et les écarts à la
normale. Elles doivent être calculées sur la seule période d'entraînement,
donc au moment de l'entraînement, sinon elles utiliseraient le futur.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

journal = logging.getLogger("aquabreizh.features")


# ============================================================
# 1. PARAMÈTRES
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]
FICHIER_ENTREE = RACINE_PROJET / "data" / "interim" / "dataset_base.parquet"
FICHIER_SORTIE = RACINE_PROJET / "data" / "processed" / "features.parquet"

HORIZONS_JOURS = (7, 14, 30, 90)          # J+90 est exploratoire
RETARDS_NIVEAU_JOURS = (1, 7, 14, 30, 60, 90)
FENETRES_METEO_JOURS = (7, 30, 60, 90)
# Une somme glissante n'est calculée que si au moins 80 % des jours de la fenêtre sont connus.
PART_MINIMALE_JOURS_CONNUS = 0.8
# Indice de pluie antérieure (veille : Ebtehaj et al.) : chaque jour passé compte 0,94 fois moins.
COEFFICIENT_PLUIE_ANTERIEURE = 0.94

# Stations exclues de la modélisation, avec leur raison (décision prise dans l'EDA, partie 2.3).
# dataset_base.parquet les garde toutes : l'EDA doit pouvoir montrer pourquoi on les exclut.
STATIONS_EXCLUES = {
    "03514X0081/PZ": "arrêtée le 30/06/2012 : aucune donnée en validation ni en test, complétude 44 %",
}

# Nomenclature BDLISA du Sandre (codes entiers -> libellés).
LIBELLES_THEME = {1: "Alluvial", 2: "Sédimentaire", 3: "Socle", 4: "Plissé", 5: "Volcanisme"}
LIBELLES_NATURE_NV3 = {5: "Aquifère", 6: "Semi-perméable", 7: "Imperméable"}
LIBELLES_MILIEU = {
    1: "Poreux", 2: "Fissuré", 3: "Karstique", 4: "Matricielle/fissures",
    5: "Karstique/fissures", 6: "Fractures et/ou fissures", 7: "Matricielle/fractures",
    8: "Matricielle/karstique", 9: "Triple porosité", 10: "Multi-milieux", 11: "Fracturé",
}

GROUPES_VARIABLES = {
    # Toujours présent : la mémoire de la nappe et la saison.
    "socle": ["niveau", *[f"niveau_j{r}" for r in RETARDS_NIVEAU_JOURS],
              "tendance_7j", "tendance_30j", "sin_jour", "cos_jour"],
    # Météo observée jusqu'au jour de la prévision.
    "meteo": [*[f"pluie_{f}j" for f in FENETRES_METEO_JOURS],
              *[f"etp_{f}j" for f in FENETRES_METEO_JOURS],
              *[f"bilan_hydrique_{f}j" for f in FENETRES_METEO_JOURS],
              "temperature_7j", "temperature_30j", "indice_pluie_anterieure"],
    # Hypothèse de la veille (Eckert et Rudolph) : produit de modèle, pas une mesure.
    "humidite_sol": ["humidite_sol_7j", "humidite_sol_30j"],
    # Variables fixes par station : utiles seulement pour un modèle global.
    "statique": ["theme_label", "nature_label", "milieu_label", "taux_artificialisation"],
}
COLONNES_CIBLES = [f"{prefixe}_j{h}" for h in HORIZONS_JOURS for prefixe in ("cible", "variation")]


# ============================================================
# 2. CONTRÔLES D'ENTRÉE
# ============================================================

def verifier_calendrier(tableau: pd.DataFrame) -> None:
    """Vérifie qu'il y a exactement une ligne par station et par jour, sans trou.

    Toutes les fonctions suivantes décalent les lignes avec shift(k) en
    supposant que « k lignes plus tôt » veut dire « k jours plus tôt ».
    transform.py garantit cette règle ; on la vérifie quand même ici.
    """
    if tableau.duplicated(subset=["code_bss", "date"]).any():
        raise ValueError("Plusieurs lignes pour une même station et une même date.")
    ecarts = tableau.groupby("code_bss", observed=True)["date"].diff().dropna()
    if (ecarts != pd.Timedelta(days=1)).any():
        raise ValueError("Le calendrier n'est pas continu : relancez transform.py.")


# ============================================================
# 3. NETTOYAGE DE LA MÉTÉO
# ============================================================

def nettoyer_meteo(tableau: pd.DataFrame) -> pd.DataFrame:
    """Remplace les valeurs physiquement impossibles par des valeurs vides.

    On ne comble aucun trou : une interpolation utiliserait la valeur
    suivante, donc le futur. Les cumuls tolèrent quelques jours manquants
    (voir PART_MINIMALE_JOURS_CONNUS), et meteo_manquante garde la trace.
    """
    tableau.loc[tableau["precipitation_mm"] < 0, "precipitation_mm"] = np.nan
    tableau.loc[~tableau["temperature_moyenne_c"].between(-30, 50), "temperature_moyenne_c"] = np.nan
    tableau.loc[tableau["et0_fao_mm"] < 0, "et0_fao_mm"] = np.nan
    tableau["meteo_manquante"] = (
        tableau[["precipitation_mm", "temperature_moyenne_c", "et0_fao_mm"]].isna().any(axis=1).astype(int)
    )
    return tableau


# ============================================================
# 4. VARIABLES CONNUES AU JOUR DE LA PRÉVISION
# ============================================================

def ajouter_saison(tableau: pd.DataFrame) -> pd.DataFrame:
    """Mois et saison en sinus et cosinus.

    Sinus et cosinus : le 31 décembre et le 1er janvier sont proches, ce
    qu'un simple numéro de jour ne dit pas. On n'ajoute ni l'année (le modèle
    ne pourrait pas prévoir une année jamais vue) ni le week-end (une nappe
    ne connaît pas les week-ends).
    """
    tableau["mois"] = tableau["date"].dt.month
    jour = tableau["date"].dt.dayofyear
    tableau["sin_jour"] = np.sin(2 * np.pi * jour / 365.25)
    tableau["cos_jour"] = np.cos(2 * np.pi * jour / 365.25)
    return tableau


def ajouter_niveaux_passes(tableau: pd.DataFrame) -> pd.DataFrame:
    """niveau_jK = niveau observé K jours AVANT la date de la ligne, et tendances."""
    par_station = tableau.groupby("code_bss", observed=True)["niveau"]
    for retard in RETARDS_NIVEAU_JOURS:
        tableau[f"niveau_j{retard}"] = par_station.shift(retard)
    tableau["tendance_7j"] = tableau["niveau"] - tableau["niveau_j7"]
    tableau["tendance_30j"] = tableau["niveau"] - tableau["niveau_j30"]
    return tableau


def _somme_glissante(serie: pd.Series, fenetre: int) -> pd.Series:
    """Somme des `fenetre` derniers jours (jour courant inclus), jamais des suivants."""
    return serie.rolling(fenetre, min_periods=int(fenetre * PART_MINIMALE_JOURS_CONNUS)).sum()


def ajouter_meteo_cumulee(tableau: pd.DataFrame) -> pd.DataFrame:
    """Cumuls de pluie et d'évapotranspiration, bilan hydrique, températures moyennes."""
    par_station = tableau.groupby("code_bss", observed=True)
    for fenetre in FENETRES_METEO_JOURS:
        tableau[f"pluie_{fenetre}j"] = par_station["precipitation_mm"].transform(_somme_glissante, fenetre)
        tableau[f"etp_{fenetre}j"] = par_station["et0_fao_mm"].transform(_somme_glissante, fenetre)
        # Bilan hydrique : la pluie qui reste après l'évapotranspiration.
        tableau[f"bilan_hydrique_{fenetre}j"] = tableau[f"pluie_{fenetre}j"] - tableau[f"etp_{fenetre}j"]
    for fenetre in (7, 30):
        tableau[f"temperature_{fenetre}j"] = par_station["temperature_moyenne_c"].transform(
            lambda s, f=fenetre: s.rolling(f, min_periods=int(f * PART_MINIMALE_JOURS_CONNUS)).mean()
        )
    return tableau


def ajouter_indice_pluie_anterieure(tableau: pd.DataFrame) -> pd.DataFrame:
    """Indice de pluie antérieure : IPA(t) = pluie(t) + 0,94 × IPA(t - 1).

    Une pluie récente compte plus qu'une pluie ancienne, sans fenêtre à choisir.
    Calcul exact par une moyenne exponentielle : IPA = moyenne / (1 - k).
    """
    k = COEFFICIENT_PLUIE_ANTERIEURE
    tableau["indice_pluie_anterieure"] = tableau.groupby("code_bss", observed=True)["precipitation_mm"].transform(
        lambda s: s.ewm(alpha=1 - k, adjust=False, ignore_na=True).mean() / (1 - k)
    )
    return tableau


def ajouter_humidite_sol(tableau: pd.DataFrame) -> pd.DataFrame:
    """Moyennes glissantes de l'humidité du sol sur 7 et 30 jours."""
    if "soil_moisture_0_to_7cm" not in tableau.columns:
        journal.warning("Humidité du sol absente : variables non créées.")
        return tableau
    par_station = tableau.groupby("code_bss", observed=True)["soil_moisture_0_to_7cm"]
    tableau["humidite_sol_7j"] = par_station.transform(lambda s: s.rolling(7, min_periods=5).mean())
    tableau["humidite_sol_30j"] = par_station.transform(lambda s: s.rolling(30, min_periods=24).mean())
    return tableau


def ajouter_libelles_bdlisa(tableau: pd.DataFrame) -> pd.DataFrame:
    """Traduit les codes BDLISA en libellés.

    Les codes sont des catégories, pas des quantités : le code 3 (Socle) n'est
    pas « plus » que le code 1 (Alluvial). Un libellé catégoriel l'indique au modèle.
    """
    for code, libelle, nomenclature in (("themeeh", "theme_label", LIBELLES_THEME),
                                         ("natureeh", "nature_label", LIBELLES_NATURE_NV3),
                                         ("milieueh", "milieu_label", LIBELLES_MILIEU)):
        if code in tableau.columns:
            tableau[libelle] = pd.to_numeric(tableau[code], errors="coerce").map(nomenclature).fillna("Inconnu").astype("category")
    return tableau


# ============================================================
# 5. CIBLES (LE FUTUR, JAMAIS DANS LES VARIABLES)
# ============================================================

def ajouter_cibles(tableau: pd.DataFrame) -> pd.DataFrame:
    """cible_jH = niveau observé H jours APRÈS la date de la ligne ; variation_jH = cible - niveau.

    Prévoir la variation plutôt que le niveau aide XGBoost, qui ne sait pas
    prévoir hors des valeurs vues à l'entraînement (été 2026 très bas).
    """
    par_station = tableau.groupby("code_bss", observed=True)["niveau"]
    for horizon in HORIZONS_JOURS:
        tableau[f"cible_j{horizon}"] = par_station.shift(-horizon)
        tableau[f"variation_j{horizon}"] = tableau[f"cible_j{horizon}"] - tableau["niveau"]
    return tableau


# ============================================================
# 6. PROGRAMME PRINCIPAL
# ============================================================

def exclure_stations(tableau: pd.DataFrame, exclues: dict[str, str] = STATIONS_EXCLUES) -> pd.DataFrame:
    """Retire les stations écartées par l'EDA, et journalise chacune avec sa raison."""
    presentes = set(tableau["code_bss"].astype(str))
    for code, raison in exclues.items():
        if code in presentes:
            journal.info("Station exclue : %s (%s)", code, raison)
        else:
            journal.warning("Station à exclure absente des données : %s", code)
    return tableau[~tableau["code_bss"].astype(str).isin(exclues)]


def construire_variables(tableau: pd.DataFrame, exclues: dict[str, str] = STATIONS_EXCLUES) -> pd.DataFrame:
    """Enchaîne toutes les étapes, dans un ordre sans dépendance cachée."""
    tableau = exclure_stations(tableau, exclues).copy()  # on ne modifie jamais le tableau reçu
    tableau["date"] = pd.to_datetime(tableau["date"])
    tableau = tableau.sort_values(["code_bss", "date"]).reset_index(drop=True)
    verifier_calendrier(tableau)

    for etape in (nettoyer_meteo, ajouter_saison, ajouter_niveaux_passes, ajouter_meteo_cumulee,
                  ajouter_indice_pluie_anterieure, ajouter_humidite_sol, ajouter_libelles_bdlisa, ajouter_cibles):
        tableau = etape(tableau)

    # astype(str) d'abord : une station exclue ne doit pas rester comme catégorie vide
    tableau["code_bss"] = tableau["code_bss"].astype(str).astype("category")
    return tableau


def journaliser_controles(tableau: pd.DataFrame) -> None:
    journal.info("Dimensions : %s, stations : %d", tableau.shape, tableau["code_bss"].nunique())
    for groupe, colonnes in GROUPES_VARIABLES.items():
        absentes = [c for c in colonnes if c not in tableau.columns]
        if absentes:
            journal.warning("Groupe %s : colonnes absentes %s", groupe, absentes)
    utilisables = tableau.dropna(subset=["niveau", "cible_j30"])
    journal.info("Lignes utilisables à J+30 (niveau et cible connus) : %d sur %d", len(utilisables), len(tableau))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    tableau = construire_variables(pd.read_parquet(FICHIER_ENTREE))
    journaliser_controles(tableau)
    FICHIER_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_parquet(FICHIER_SORTIE, index=False)
    journal.info("Fichier créé : %s (%d lignes)", FICHIER_SORTIE, len(tableau))


if __name__ == "__main__":
    main()