"""
AquaBreizh - Extraction des données piézométriques Hub'Eau.

Ce script réalise deux opérations :
1. télécharger les stations piézométriques de Bretagne (départements 22, 29, 35 et 56) ;
2. télécharger les chroniques (mesures journalières de niveau) de ces stations,
   à partir du 1er janvier 2000.

Organisation des données :
    data/raw/piezometrie/stations/stations_bretagne.json
    data/raw/piezometrie/chroniques/<code_bss>.json   (le « / » du code devient « _ »)

Principe : ce sont des données BRUTES. On ne les nettoie pas ici ; le nettoyage
se fait dans transform.py. On vérifie en revanche qu'elles sont COMPLÈTES :
le nombre de mesures reçues doit égaler le nombre annoncé par Hub'Eau.

Utilisation :
    python3 src/etl/extract_piezometrie.py                 # télécharge ce qui manque
    python3 src/etl/extract_piezometrie.py --mise-a-jour   # ajoute aussi les mesures récentes

Le programme s'arrête avec un code d'erreur si une station échoue ou reste
incomplète : run_pipeline.py s'arrête alors aussi, au lieu de continuer avec
des données partielles.
"""

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

journal = logging.getLogger("aquabreizh.piezometrie")


# ============================================================
# 1. PARAMÈTRES
# ============================================================

# Ce fichier est dans src/etl/ : parents[2] est la racine du projet.
RACINE_PROJET = Path(__file__).resolve().parents[2]
DOSSIER_BRUT = RACINE_PROJET / "data" / "raw" / "piezometrie"
FICHIER_STATIONS = DOSSIER_BRUT / "stations" / "stations_bretagne.json"
DOSSIER_CHRONIQUES = DOSSIER_BRUT / "chroniques"

URL_STATIONS = "https://hubeau.eaufrance.fr/api/v1/niveaux_nappes/stations"
URL_CHRONIQUES = "https://hubeau.eaufrance.fr/api/v1/niveaux_nappes/chroniques"

DEPARTEMENTS_BRETAGNE = "22,29,35,56"
DATE_DEBUT = "2000-01-01"
NB_STATIONS_ATTENDU = 57  # repère du périmètre, pas un blocage

TAILLE_PAGE = 5000
# Hub'Eau refuse d'aller au-delà d'un certain nombre de lignes pour une même
# requête paginée (20 000 d'après la documentation, à vérifier). Au-delà, on
# coupe la période en deux, autant de fois que nécessaire.
LIMITE_LIGNES_PAR_REQUETE = 20_000

PAUSE_ENTRE_APPELS_S = 0.5
NB_TENTATIVES = 3
DELAI_MAX_REPONSE_S = 30
AGENT_UTILISATEUR = "AquaBreizh/1.0"


# ============================================================
# 2. APPEL À L'API, AVEC NOUVELLES TENTATIVES
# ============================================================

def creer_session() -> requests.Session:
    """Session HTTP réutilisée pour tous les appels (plus rapide qu'un appel isolé)."""
    session = requests.Session()
    session.headers.update({"User-Agent": AGENT_UTILISATEUR})
    return session


def appeler_api(session, url: str, parametres: dict) -> dict:
    """Appelle Hub'Eau et renvoie le JSON.

    - erreur réseau, erreur du serveur (5xx) ou limite d'appels (429) :
      nouvelle tentative après une pause qui double (2, 4 s…) ;
    - autre erreur 4xx (paramètre faux, par exemple) : inutile de réessayer,
      on arrête tout de suite avec le message de Hub'Eau.
    Hub'Eau répond 206 quand il reste des pages : c'est un succès.
    """
    for tentative in range(1, NB_TENTATIVES + 1):
        try:
            reponse = session.get(url, params=parametres, timeout=DELAI_MAX_REPONSE_S)
        except requests.RequestException as erreur:
            probleme = f"erreur réseau : {erreur}"
        else:
            if reponse.status_code < 400:
                return reponse.json()
            if 400 <= reponse.status_code < 500 and reponse.status_code != 429:
                raise ValueError(f"Hub'Eau refuse la requête ({reponse.status_code}) : {reponse.text[:300]}")
            probleme = f"code HTTP {reponse.status_code}"

        if tentative == NB_TENTATIVES:
            raise RuntimeError(f"Hub'Eau indisponible après {NB_TENTATIVES} tentatives ({probleme}).")
        pause = 2 ** tentative
        journal.warning("%s. Nouvelle tentative dans %d s (%d/%d).", probleme, pause, tentative, NB_TENTATIVES)
        time.sleep(pause)


def telecharger_pages(session, url: str, parametres: dict) -> tuple[list, int | None]:
    """Récupère toutes les pages d'une requête. Renvoie (lignes, nombre annoncé)."""
    lignes, annonce, page = [], None, 1
    while True:
        contenu = appeler_api(session, url, {**parametres, "page": page, "size": TAILLE_PAGE})
        if annonce is None:
            annonce = contenu.get("count")
        donnees = contenu.get("data", [])
        lignes.extend(donnees)
        if len(donnees) < TAILLE_PAGE or (annonce is not None and len(lignes) >= annonce):
            return lignes, annonce
        page += 1
        time.sleep(PAUSE_ENTRE_APPELS_S)


# ============================================================
# 3. STATIONS
# ============================================================

def telecharger_stations(session) -> dict:
    """Télécharge les stations des quatre départements bretons et vérifie qu'il n'en manque pas."""
    stations, annonce = telecharger_pages(session, URL_STATIONS, {"code_departement": DEPARTEMENTS_BRETAGNE})
    if annonce is not None and len(stations) != annonce:
        raise ValueError(f"Stations incomplètes : {len(stations)} reçues sur {annonce} annoncées.")
    return {
        "date_extraction": datetime.now(timezone.utc).isoformat(),
        "source": URL_STATIONS,
        "count": len(stations),
        "data": stations,
    }


def charger_stations(session) -> list:
    """Lit stations_bretagne.json, ou le crée depuis Hub'Eau s'il n'existe pas."""
    if FICHIER_STATIONS.exists():
        journal.info("Stations lues depuis %s", FICHIER_STATIONS)
        contenu = json.loads(FICHIER_STATIONS.read_text(encoding="utf-8"))
    else:
        journal.info("Fichier des stations absent : téléchargement depuis Hub'Eau.")
        contenu = telecharger_stations(session)
        ecrire_json(FICHIER_STATIONS, contenu)
    return contenu.get("data", [])


# ============================================================
# 4. CHRONIQUES
# ============================================================

def fichier_chronique(code_bss: str) -> Path:
    """Exemple : 02388X0060/F1 devient chroniques/02388X0060_F1.json."""
    nom_sur = code_bss.replace("/", "_").replace("\\", "_")
    return DOSSIER_CHRONIQUES / f"{nom_sur}.json"


def couper_en_deux(debut: str, fin: str) -> list:
    """Coupe [debut, fin] en deux moitiés qui se suivent, sans trou ni chevauchement."""
    d, f = date.fromisoformat(debut), date.fromisoformat(fin)
    milieu = d + (f - d) // 2
    return [(debut, milieu.isoformat()), ((milieu + timedelta(days=1)).isoformat(), fin)]


def telecharger_mesures(session, code_bss: str, debut: str, fin: str) -> list:
    """Télécharge les mesures d'une station entre deux dates, en vérifiant qu'elles sont complètes.

    Si Hub'Eau annonce plus de lignes que sa limite par requête, on coupe la
    période en deux et on recommence sur chaque moitié. Chaque coupe divise la
    période par deux : on finit toujours sous la limite, sauf si une seule
    journée la dépasse, ce qui est signalé comme une erreur.
    """
    parametres = {"code_bss": code_bss, "date_debut_mesure": debut, "date_fin_mesure": fin}
    premiere = appeler_api(session, URL_CHRONIQUES, {**parametres, "page": 1, "size": 1})
    annonce = premiere.get("count") or 0

    if annonce > LIMITE_LIGNES_PAR_REQUETE:
        if debut == fin:
            raise ValueError(f"{code_bss} : {annonce} mesures pour la seule journée du {debut}, au-delà de la limite.")
        journal.info("  %d mesures annoncées du %s au %s : période coupée en deux.", annonce, debut, fin)
        mesures = []
        for debut_moitie, fin_moitie in couper_en_deux(debut, fin):
            mesures.extend(telecharger_mesures(session, code_bss, debut_moitie, fin_moitie))
        return mesures

    mesures, annonce = telecharger_pages(session, URL_CHRONIQUES, parametres)
    if annonce is not None and len(mesures) != annonce:
        raise ValueError(f"Chronique incomplète pour {code_bss} : {len(mesures)} mesures sur {annonce} annoncées.")
    return mesures


def fusionner_mesures(anciennes: list, nouvelles: list) -> list:
    """Ajoute les nouvelles mesures sans doublon (une mesure par date) et trie par date."""
    par_date = {m["date_mesure"]: m for m in anciennes}
    par_date.update({m["date_mesure"]: m for m in nouvelles})  # une nouvelle valeur remplace l'ancienne
    return [par_date[d] for d in sorted(par_date)]


def traiter_station(session, code_bss: str, mise_a_jour: bool) -> str:
    """Télécharge ou complète la chronique d'une station. Renvoie ce qui a été fait."""
    chemin = fichier_chronique(code_bss)
    aujourd_hui = date.today().isoformat()

    if chemin.exists() and not mise_a_jour:
        return "deja_presente"

    if chemin.exists():
        contenu = json.loads(chemin.read_text(encoding="utf-8"))
        anciennes = contenu.get("data", [])
        derniere = max((m["date_mesure"] for m in anciennes), default=None)
        debut = (date.fromisoformat(derniere) + timedelta(days=1)).isoformat() if derniere else DATE_DEBUT
        if debut > aujourd_hui:
            return "a_jour"
        nouvelles = telecharger_mesures(session, code_bss, debut, aujourd_hui)
        mesures = fusionner_mesures(anciennes, nouvelles)
        resultat = "mise_a_jour"
    else:
        mesures = telecharger_mesures(session, code_bss, DATE_DEBUT, aujourd_hui)
        resultat = "nouvelle"

    ecrire_json(chemin, {
        "date_extraction": datetime.now(timezone.utc).isoformat(),
        "code_bss": code_bss,
        "date_debut_extraction": DATE_DEBUT,
        "count_extrait": len(mesures),
        "data": mesures,
    })
    journal.info("  %s : %d mesures enregistrées.", resultat, len(mesures))
    return resultat


# ============================================================
# 5. ÉCRITURE SÛRE
# ============================================================

def ecrire_json(chemin: Path, contenu: dict) -> None:
    """Écrit d'abord un fichier temporaire, puis le renomme.

    Pourquoi : si le programme est interrompu en pleine écriture, on ne garde
    pas un fichier à moitié écrit, qui serait ensuite pris pour une chronique
    complète et jamais retéléchargé.
    """
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".json.tmp")
    temporaire.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")
    temporaire.replace(chemin)


# ============================================================
# 6. PROGRAMME PRINCIPAL
# ============================================================

def extraire(mise_a_jour: bool = False, session=None) -> dict:
    """Traite toutes les stations et renvoie le bilan (station -> résultat)."""
    session = session or creer_session()
    stations = charger_stations(session)
    journal.info("Nombre de stations : %d", len(stations))
    if len(stations) != NB_STATIONS_ATTENDU:
        journal.warning("%d stations au lieu de %d : vérifier le périmètre.", len(stations), NB_STATIONS_ATTENDU)

    bilan = {}
    for numero, station in enumerate(stations, start=1):
        code_bss = station.get("code_bss")
        if not code_bss:
            journal.error("[%d/%d] Station sans code BSS : ignorée.", numero, len(stations))
            bilan[f"sans_code_{numero}"] = "echec"
            continue
        journal.info("[%d/%d] %s", numero, len(stations), code_bss)
        try:
            bilan[code_bss] = traiter_station(session, code_bss, mise_a_jour)
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as erreur:
            journal.error("  échec : %s", erreur)
            bilan[code_bss] = "echec"
        time.sleep(PAUSE_ENTRE_APPELS_S)
    return bilan


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction piézométrique Hub'Eau (Bretagne)")
    parser.add_argument("--mise-a-jour", action="store_true",
                        help="ajouter les mesures récentes aux chroniques déjà téléchargées")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    bilan = extraire(mise_a_jour=arguments.mise_a_jour)
    compte = {etat: list(bilan.values()).count(etat) for etat in sorted(set(bilan.values()))}
    journal.info("Bilan : %s", compte)

    echecs = [code for code, etat in bilan.items() if etat == "echec"]
    if echecs:
        journal.error("%d station(s) en échec : %s", len(echecs), echecs)
        sys.exit(1)  # run_pipeline.py s'arrête : on ne continue pas avec des données partielles


if __name__ == "__main__":
    main()