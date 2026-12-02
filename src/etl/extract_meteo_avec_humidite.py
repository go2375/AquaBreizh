"""
AquaBreizh - Extraction des données météorologiques historiques, par station.

Source : API d'archives d'Open-Meteo (réanalyses météorologiques), gratuite et sans clé.

Pour chaque station piézométrique, on récupère au point exact de la station :
- précipitations journalières (mm) ;
- température moyenne journalière (°C) ;
- évapotranspiration de référence FAO (mm) ;
- humidité du sol de 0 à 7 cm (m³/m³), donnée horaire ramenée en moyenne journalière.

Pourquoi un point par station et pas par département :
avec un seul point par département, une station de Quimperlé recevait la météo
de Brest. La pluie qui recharge une nappe est locale : la météo doit venir du
lieu de la station.

Organisation des données :
    data/raw/meteo/stations/<code_bss>.json   réponse brute d'Open-Meteo, une par station
    data/processed/meteo_historique_stations.parquet   une ligne par station et par jour

Une station déjà téléchargée n'est pas redemandée (reprise après interruption,
et économie d'appels à l'API). Pour tout retélécharger, supprimez le dossier brut.

Note sur l'humidité du sol : c'est une donnée de modèle (réanalyse), pas une mesure.
Elle est testée par ablation dans le benchmark (avec et sans).
"""

import json
import logging
import random
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

journal = logging.getLogger("aquabreizh.meteo")


# ============================================================
# 1. PARAMÈTRES
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]

FICHIER_STATIONS = RACINE_PROJET / "data" / "raw" / "piezometrie" / "stations" / "stations_bretagne.json"
DOSSIER_BRUT = RACINE_PROJET / "data" / "raw" / "meteo" / "stations"
FICHIER_SORTIE = RACINE_PROJET / "data" / "processed" / "meteo_historique_stations.parquet"

URL_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
DELAI_MAX_REPONSE_S = 60
NB_TENTATIVES = 5
PAUSE_ENTRE_APPELS_S = 3  # politesse envers un service gratuit

DATE_DEBUT = "2000-01-01"
# Les archives sont publiées avec quelques jours de retard : on s'arrête avant,
# pour ne pas enregistrer des derniers jours vides. Délai à vérifier dans la
# documentation d'Open-Meteo.
DELAI_PUBLICATION_ARCHIVE_JOURS = 7
FUSEAU_HORAIRE = "Europe/Paris"

VARIABLES_JOURNALIERES = {
    # nom Open-Meteo : nom dans AquaBreizh
    "precipitation_sum": "precipitation_mm",
    "temperature_2m_mean": "temperature_moyenne_c",
    "et0_fao_evapotranspiration": "et0_fao_mm",
}
VARIABLE_HORAIRE_SOL = "soil_moisture_0_to_7cm"
COLONNES_SORTIE = ["code_bss", "date", *VARIABLES_JOURNALIERES.values(), VARIABLE_HORAIRE_SOL]


def date_de_fin() -> str:
    """Dernier jour demandé : aujourd'hui moins le délai de publication des archives."""
    return (date.today() - timedelta(days=DELAI_PUBLICATION_ARCHIVE_JOURS)).isoformat()


# ============================================================
# 2. APPEL À L'API, AVEC NOUVELLES TENTATIVES
# ============================================================

def appeler_api(url: str, parametres: dict, session=requests) -> dict:
    """Appelle l'API et renvoie le JSON, en réessayant en cas de problème.

    - erreur réseau ou erreur du serveur : nouvelle tentative avec une pause
      qui double à chaque fois (2, 4, 8 s…), plus un peu de hasard ;
    - limite d'appels atteinte (code 429) : on attend le délai demandé par le serveur.
    `session` permet aux tests de remplacer internet par une fausse réponse.
    """
    for tentative in range(1, NB_TENTATIVES + 1):
        try:
            reponse = session.get(url, params=parametres, timeout=DELAI_MAX_REPONSE_S)
            if reponse.status_code == 429:
                attente = reponse.headers.get("Retry-After", "")
                pause = int(attente) if attente.isdigit() else 2 ** tentative + random.uniform(0, 1)
                journal.warning("Limite d'appels atteinte (429). Pause de %.1f s (%d/%d).", pause, tentative, NB_TENTATIVES)
                time.sleep(pause)
                continue
            reponse.raise_for_status()
            return reponse.json()
        except requests.RequestException as erreur:
            if tentative == NB_TENTATIVES:
                raise
            pause = 2 ** tentative + random.uniform(0, 1)
            journal.warning("Erreur d'appel : %s. Pause de %.1f s (%d/%d).", erreur, pause, tentative, NB_TENTATIVES)
            time.sleep(pause)
    raise RuntimeError(f"Open-Meteo ne répond pas après {NB_TENTATIVES} tentatives.")


def telecharger_meteo(latitude: float, longitude: float, session=requests) -> dict:
    """Demande toute la période d'étude pour un point."""
    parametres = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": DATE_DEBUT,
        "end_date": date_de_fin(),
        "daily": ",".join(VARIABLES_JOURNALIERES),
        "hourly": VARIABLE_HORAIRE_SOL,
        "timezone": FUSEAU_HORAIRE,
    }
    return appeler_api(URL_ARCHIVE, parametres, session=session)


# ============================================================
# 3. CONVERSION EN TABLEAU JOURNALIER
# ============================================================

def reponse_en_tableau(reponse: dict, code_bss: str) -> pd.DataFrame:
    """Transforme la réponse d'Open-Meteo en une ligne par jour.

    L'humidité du sol arrive heure par heure : on fait la moyenne de chaque jour.
    """
    journalier = reponse.get("daily")
    if not journalier:
        raise ValueError(f"Bloc 'daily' absent de la réponse pour la station {code_bss}.")
    manquantes = ({"time"} | set(VARIABLES_JOURNALIERES)) - set(journalier)
    if manquantes:
        raise ValueError(f"Variables absentes pour la station {code_bss} : {sorted(manquantes)}")

    tableau = pd.DataFrame(journalier).rename(columns={"time": "date", **VARIABLES_JOURNALIERES})
    tableau["date"] = pd.to_datetime(tableau["date"])

    horaire = reponse.get("hourly") or {}
    if VARIABLE_HORAIRE_SOL in horaire:
        sol = pd.DataFrame({
            "date": pd.to_datetime(horaire["time"]).floor("D"),
            VARIABLE_HORAIRE_SOL: pd.to_numeric(pd.Series(horaire[VARIABLE_HORAIRE_SOL]), errors="coerce"),
        })
        sol_journalier = sol.groupby("date", as_index=False)[VARIABLE_HORAIRE_SOL].mean()
        tableau = tableau.merge(sol_journalier, on="date", how="left")
    else:
        journal.warning("Pas d'humidité du sol pour la station %s.", code_bss)
        tableau[VARIABLE_HORAIRE_SOL] = float("nan")

    for colonne in [*VARIABLES_JOURNALIERES.values(), VARIABLE_HORAIRE_SOL]:
        tableau[colonne] = pd.to_numeric(tableau[colonne], errors="coerce")
    tableau["code_bss"] = code_bss
    return tableau[COLONNES_SORTIE]


# ============================================================
# 4. CONTRÔLES QUALITÉ
# ============================================================

def controler_meteo(tableau: pd.DataFrame, stations_attendues: set) -> None:
    """Arrête le programme si les données sont incohérentes.

    On contrôle AVANT tout dédoublonnage : un doublon est un symptôme
    à comprendre, pas à effacer en silence.
    """
    if tableau.empty:
        raise ValueError("Le tableau météo est vide.")
    if tableau["date"].isna().any():
        raise ValueError("Certaines dates météo sont invalides.")

    doublons = tableau.duplicated(subset=["code_bss", "date"]).sum()
    if doublons:
        raise ValueError(f"{doublons} doublons station-date détectés.")

    if (tableau["precipitation_mm"] < 0).any():
        raise ValueError("Des précipitations négatives ont été détectées.")
    if (tableau["et0_fao_mm"] < 0).any():
        raise ValueError("Des évapotranspirations négatives ont été détectées.")
    sol = tableau[VARIABLE_HORAIRE_SOL].dropna()
    if ((sol < 0) | (sol > 1)).any():
        raise ValueError("Des humidités du sol hors de l'intervalle [0, 1] m³/m³ ont été détectées.")

    manquantes = stations_attendues - set(tableau["code_bss"])
    if manquantes:
        raise ValueError(f"Stations sans météo : {sorted(manquantes)}")

    # Jours manquants : les cumuls sur 30, 60 ou 90 jours seraient faussés.
    for code, groupe in tableau.groupby("code_bss"):
        attendus = (groupe["date"].max() - groupe["date"].min()).days + 1
        if len(groupe) != attendus:
            raise ValueError(f"Station {code} : {attendus - len(groupe)} jour(s) manquant(s) dans la météo.")
    journal.info("Contrôles qualité réussis.")


# ============================================================
# 5. STATIONS ET FICHIERS
# ============================================================

def charger_points_stations(chemin: Path = FICHIER_STATIONS) -> pd.DataFrame:
    """Lit les coordonnées des stations (x = longitude, y = latitude, en WGS84)."""
    stations = pd.DataFrame(json.loads(chemin.read_text(encoding="utf-8"))["data"])
    points = stations[["code_bss", "x", "y"]].rename(columns={"x": "longitude", "y": "latitude"})
    sans_coordonnees = points[["longitude", "latitude"]].isna().any(axis=1)
    if sans_coordonnees.any():
        journal.warning("%d station(s) sans coordonnées, ignorées.", sans_coordonnees.sum())
    return points[~sans_coordonnees].drop_duplicates("code_bss")


def fichier_brut(code_bss: str) -> Path:
    """Nom de fichier sûr pour une station (le code BSS contient un « / »)."""
    nom_sur = code_bss.replace("/", "_").replace("\\", "_")
    return DOSSIER_BRUT / f"{nom_sur}.json"


def obtenir_reponse(station, session=requests) -> dict:
    """Relit la réponse brute si elle existe, sinon la télécharge et l'enregistre."""
    chemin = fichier_brut(station.code_bss)
    if chemin.exists():
        return json.loads(chemin.read_text(encoding="utf-8"))["reponse"]
    reponse = telecharger_meteo(station.latitude, station.longitude, session=session)
    DOSSIER_BRUT.mkdir(parents=True, exist_ok=True)
    contenu = {
        "telecharge_le": datetime.now(timezone.utc).isoformat(),
        "source": "Open-Meteo, API d'archives",
        "code_bss": station.code_bss,
        "latitude": station.latitude,
        "longitude": station.longitude,
        "reponse": reponse,
    }
    chemin.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")
    time.sleep(PAUSE_ENTRE_APPELS_S)
    return reponse


# ============================================================
# 6. PROGRAMME PRINCIPAL
# ============================================================

def extraire_meteo_stations(session=requests) -> pd.DataFrame:
    """Récupère et contrôle la météo de toutes les stations."""
    points = charger_points_stations()
    morceaux, echecs = [], []
    for numero, station in enumerate(points.itertuples(index=False), start=1):
        journal.info("[%d/%d] Météo de la station %s", numero, len(points), station.code_bss)
        try:
            morceaux.append(reponse_en_tableau(obtenir_reponse(station, session=session), station.code_bss))
        except (requests.RequestException, ValueError) as erreur:
            journal.error("Station %s : échec (%s)", station.code_bss, erreur)
            echecs.append(station.code_bss)
    if echecs:
        journal.error("%d station(s) en échec : %s", len(echecs), echecs)

    tableau = pd.concat(morceaux, ignore_index=True).sort_values(["code_bss", "date"]).reset_index(drop=True)
    controler_meteo(tableau, set(points["code_bss"]))
    return tableau


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    tableau = extraire_meteo_stations()
    FICHIER_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_parquet(FICHIER_SORTIE, index=False)
    journal.info("Fichier créé : %s (%d lignes, %d stations, du %s au %s)",
                 FICHIER_SORTIE, len(tableau), tableau["code_bss"].nunique(),
                 tableau["date"].min().date(), tableau["date"].max().date())
    journal.info("Valeurs manquantes par colonne :\n%s", tableau.isna().sum())


if __name__ == "__main__":
    main()