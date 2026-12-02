"""
AquaBreizh - Assemblage du jeu de données de base.

Réunit en un seul tableau :
- les niveaux piézométriques (Hub'Eau, extract_piezometrie.py) ;
- les informations des stations (département, commune, coordonnées) ;
- la météo au point de chaque station (Open-Meteo, extract_meteo_avec_humidite.py) ;
- le contexte hydrogéologique BDLISA (extract_static.py) ;
- le taux d'artificialisation de la commune, s'il existe (extract_land_cover.py).

Sortie : data/interim/dataset_base.parquet
Règle : une ligne = une station et un JOUR DE CALENDRIER.

Pourquoi un jour de calendrier, même sans mesure de niveau :
la pluie tombe aussi les jours où le niveau n'est pas mesuré. Si on ne gardait
que les jours avec mesure, les cumuls de pluie sur 30, 60 ou 90 jours
oublieraient ces jours-là, et « 7 lignes plus tôt » ne voudrait plus dire
« 7 jours plus tôt ». Les jours sans mesure ont donc un niveau vide (NaN),
qui n'est JAMAIS comblé ici avec des valeurs futures.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

journal = logging.getLogger("aquabreizh.transform")


# ============================================================
# 1. PARAMÈTRES
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]


@dataclass
class Chemins:
    """Tous les fichiers lus et écrits. Les tests en passent d'autres."""
    chroniques: Path = RACINE_PROJET / "data" / "raw" / "piezometrie" / "chroniques"
    stations: Path = RACINE_PROJET / "data" / "raw" / "piezometrie" / "stations" / "stations_bretagne.json"
    meteo: Path = RACINE_PROJET / "data" / "processed" / "meteo_historique_stations.parquet"
    bdlisa: Path = RACINE_PROJET / "data" / "processed" / "contexte_bdlisa.parquet"
    artificialisation: Path = RACINE_PROJET / "data" / "processed" / "artificialisation_bretagne.parquet"
    sortie: Path = RACINE_PROJET / "data" / "interim" / "dataset_base.parquet"


# Qualifications Hub'Eau à exclure. Vérifiez les libellés exacts dans le journal
# (« Répartition des qualifications ») : un libellé mal écrit n'exclurait rien.
QUALIFICATIONS_EXCLUES = {"Incorrecte", "Incertaine", "Douteuse"}

COLONNES_METEO = ["precipitation_mm", "temperature_moyenne_c", "et0_fao_mm", "soil_moisture_0_to_7cm"]
COLONNES_BDLISA = ["CodeEH", "libelleeh", "niveaueh", "natureeh", "milieueh", "themeeh", "nb_entites_bdlisa"]
COLONNES_ARTIFICIALISATION = ["annee_clc", "taux_artificialisation"]


# ============================================================
# 2. NIVEAUX PIÉZOMÉTRIQUES
# ============================================================

def charger_niveaux(dossier: Path) -> pd.DataFrame:
    """Lit toutes les chroniques : une ligne par mesure utilisable."""
    lignes = []
    for fichier in sorted(dossier.glob("*.json")):
        contenu = json.loads(fichier.read_text(encoding="utf-8"))
        for mesure in contenu.get("data", []):
            lignes.append({
                "code_bss": mesure.get("code_bss", contenu.get("code_bss")),
                "date": mesure.get("date_mesure"),
                "niveau": mesure.get("niveau_nappe_eau"),
                "profondeur_nappe": mesure.get("profondeur_nappe"),
                "qualification": mesure.get("qualification"),
            })
    if not lignes:
        raise ValueError(f"Aucune mesure trouvée dans {dossier}.")

    niveaux = pd.DataFrame(lignes)
    niveaux["date"] = pd.to_datetime(niveaux["date"], errors="coerce")
    for colonne in ["niveau", "profondeur_nappe"]:
        niveaux[colonne] = pd.to_numeric(niveaux[colonne], errors="coerce")
    niveaux = niveaux.dropna(subset=["code_bss", "date", "niveau"])
    journal.info("Mesures lues : %d, stations : %d", len(niveaux), niveaux["code_bss"].nunique())
    return niveaux


def exclure_qualifications(niveaux: pd.DataFrame) -> pd.DataFrame:
    """Retire les mesures dont la qualité est signalée comme mauvaise par Hub'Eau."""
    repartition = niveaux["qualification"].value_counts(dropna=False)
    journal.info("Répartition des qualifications :\n%s", repartition.to_string())
    absentes = QUALIFICATIONS_EXCLUES - set(repartition.index)
    if absentes:
        journal.info("Libellés à exclure jamais rencontrés (vérifier l'orthographe) : %s", sorted(absentes))
    gardees = niveaux[~niveaux["qualification"].isin(QUALIFICATIONS_EXCLUES)]
    journal.info("%d mesure(s) retirée(s) pour qualification.", len(niveaux) - len(gardees))
    return gardees


def une_mesure_par_jour(niveaux: pd.DataFrame) -> pd.DataFrame:
    """S'il y a plusieurs mesures le même jour pour une station, on garde leur moyenne.

    Une moyenne est plus juste que « garder la dernière », qui dépendrait
    de l'ordre des lignes.
    """
    niveaux = niveaux.assign(date=niveaux["date"].dt.normalize())
    plusieurs = niveaux.duplicated(subset=["code_bss", "date"]).sum()
    if plusieurs:
        journal.warning("%d mesure(s) en plus le même jour : moyenne journalière.", plusieurs)
    return niveaux.groupby(["code_bss", "date"], as_index=False)[["niveau", "profondeur_nappe"]].mean()


def completer_calendrier(niveaux: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par jour, de la première à la dernière mesure de chaque station.

    Les jours sans mesure ont un niveau vide (NaN) : aucun comblement ici.
    """
    morceaux = []
    for code, serie in niveaux.groupby("code_bss"):
        jours = pd.date_range(serie["date"].min(), serie["date"].max(), freq="D")
        complet = serie.set_index("date").reindex(jours).rename_axis("date").reset_index()
        complet["code_bss"] = code
        morceaux.append(complet)
    resultat = pd.concat(morceaux, ignore_index=True)
    manquants = resultat["niveau"].isna().mean()
    journal.info("Calendrier complété : %d lignes, %.1f %% de jours sans mesure.", len(resultat), 100 * manquants)
    return resultat


# ============================================================
# 3. AUTRES SOURCES
# ============================================================

def charger_stations(chemin: Path) -> pd.DataFrame:
    """Informations fixes des stations : département, commune, coordonnées."""
    stations = pd.DataFrame(json.loads(chemin.read_text(encoding="utf-8"))["data"])
    colonne_insee = next((c for c in stations.columns if "commune" in c.lower() and "insee" in c.lower()), None)
    if colonne_insee is None:
        journal.warning("Aucune colonne de code INSEE dans les stations.")
    resultat = pd.DataFrame({
        "code_bss": stations["code_bss"],
        "code_departement": stations.get("code_departement", pd.Series(dtype="object")).astype("string").str.extract(r"(\d{2})")[0],
        "code_insee": stations[colonne_insee].astype("string").str.extract(r"(\d{5})")[0] if colonne_insee else pd.NA,
        "x": stations.get("x"),
        "y": stations.get("y"),
    })
    doublons = resultat["code_bss"].duplicated().sum()
    if doublons:
        raise ValueError(f"{doublons} code(s) BSS en double dans le fichier des stations.")
    return resultat


def charger_meteo(chemin: Path) -> pd.DataFrame:
    """Météo journalière par station (code_bss, date)."""
    meteo = pd.read_parquet(chemin)
    meteo["date"] = pd.to_datetime(meteo["date"]).dt.normalize()
    manquantes = [c for c in ["code_bss", "date", *COLONNES_METEO] if c not in meteo.columns]
    if manquantes:
        raise ValueError(f"Colonnes absentes du fichier météo : {manquantes}. "
                         "Relancez extract_meteo_avec_humidite.py (version par station).")
    return meteo[["code_bss", "date", *COLONNES_METEO]]


def charger_bdlisa(chemin: Path) -> pd.DataFrame:
    """Contexte BDLISA : une ligne par station (garanti par extract_static.py)."""
    bdlisa = pd.read_parquet(chemin)
    return bdlisa[["code_bss", *[c for c in COLONNES_BDLISA if c in bdlisa.columns]]]


def charger_artificialisation(chemin: Path) -> pd.DataFrame | None:
    """Taux d'artificialisation par station, ou None si le fichier n'existe pas.

    Cette variable est testée par ablation : son absence ne doit pas bloquer le pipeline.
    """
    if not chemin.exists():
        journal.warning("Artificialisation absente (%s) : colonnes laissées vides.", chemin.name)
        return None
    artificialisation = pd.read_parquet(chemin)
    taux = pd.to_numeric(artificialisation["taux_artificialisation"], errors="coerce")
    if ((taux < 0) | (taux > 1)).any():
        raise ValueError("Des taux d'artificialisation sont hors de l'intervalle [0, 1].")
    return artificialisation[["code_bss", *COLONNES_ARTIFICIALISATION]]


# ============================================================
# 4. ASSEMBLAGE
# ============================================================

def assembler(chemins: Chemins) -> pd.DataFrame:
    """Construit le tableau final, une ligne par station et par jour.

    validate="many_to_one" : pandas s'arrête si la table de droite contient
    une clé en double. Sans ce contrôle, une jointure peut dupliquer des
    lignes sans aucun message.
    """
    niveaux = completer_calendrier(une_mesure_par_jour(exclure_qualifications(charger_niveaux(chemins.chroniques))))
    nb_stations = niveaux["code_bss"].nunique()

    tableau = niveaux.merge(charger_stations(chemins.stations), on="code_bss", how="left", validate="many_to_one")
    tableau = tableau.merge(charger_meteo(chemins.meteo), on=["code_bss", "date"], how="left", validate="one_to_one")
    tableau = tableau.merge(charger_bdlisa(chemins.bdlisa), on="code_bss", how="left", validate="many_to_one")

    artificialisation = charger_artificialisation(chemins.artificialisation)
    if artificialisation is None:
        for colonne in COLONNES_ARTIFICIALISATION:
            tableau[colonne] = float("nan")
    else:
        tableau = tableau.merge(artificialisation, on="code_bss", how="left", validate="many_to_one")

    if tableau["code_bss"].nunique() != nb_stations:
        raise ValueError("Des stations ont été perdues pendant l'assemblage.")
    return tableau.sort_values(["code_bss", "date"]).reset_index(drop=True)


def journaliser_controles(tableau: pd.DataFrame) -> None:
    """Résumé de qualité, pour repérer d'un coup d'œil ce qui manque."""
    journal.info("Dimensions : %s, stations : %d, période : %s → %s",
                 tableau.shape, tableau["code_bss"].nunique(), tableau["date"].min().date(), tableau["date"].max().date())
    jours_sans_meteo = tableau["precipitation_mm"].isna()
    if jours_sans_meteo.any():
        par_station = tableau[jours_sans_meteo].groupby("code_bss").size().sort_values(ascending=False)
        journal.warning("Jours sans météo, par station (les 10 premières) :\n%s", par_station.head(10).to_string())
    sans_bdlisa = tableau.groupby("code_bss")["CodeEH"].first().isna().sum() if "CodeEH" in tableau else None
    journal.info("Stations sans entité BDLISA : %s", sans_bdlisa)
    journal.info("Valeurs manquantes par colonne :\n%s", tableau.isna().sum().to_string())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    chemins = Chemins()
    tableau = assembler(chemins)
    journaliser_controles(tableau)
    chemins.sortie.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_parquet(chemins.sortie, index=False)
    journal.info("Fichier créé : %s (%d lignes)", chemins.sortie, len(tableau))


if __name__ == "__main__":
    main()