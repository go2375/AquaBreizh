"""Lance toute la chaîne de données AquaBreizh, dans l'ordre, et s'arrête à la première erreur.

Ordre des étapes (chaque étape lit ce que produisent les précédentes) :

1. piezometrie        extract_piezometrie.py          stations et chroniques Hub'Eau
2. meteo              extract_meteo_avec_humidite.py  météo et humidité du sol au point de chaque station
3. bdlisa             extract_static.py               entité hydrogéologique BDLISA de chaque station
4. artificialisation  extract_land_cover.py           taux d'artificialisation CORINE Land Cover
5. transform          transform.py                    tableau journalier continu (dataset_base.parquet)
6. variables          build_features.py               variables sans fuite et cibles (features.parquet)

Chaque script reste lançable seul. Ce fichier ne fait que les enchaîner, vérifier que chacun
a bien produit son fichier et garder un journal daté dans logs/.

Exemples :
    python src/etl/_run_pipeline.py                      # toute la chaîne
    python src/etl/_run_pipeline.py --mise-a-jour        # données récentes Hub'Eau et Open-Meteo
    python src/etl/_run_pipeline.py --depuis transform   # relancer sans retélécharger
    python src/etl/_run_pipeline.py --sans-artificialisation
    python src/etl/_run_pipeline.py --liste              # afficher les étapes sans rien lancer
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

# ============================================================
# 1. PARAMÈTRES
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]
DOSSIER_JOURNAUX = RACINE_PROJET / "logs"

journal = logging.getLogger("pipeline")


@dataclass(frozen=True)
class Etape:
    """Une étape de la chaîne : le script à lancer et les fichiers qu'il doit produire."""

    nom: str
    script: Path
    sorties: tuple[Path, ...]
    description: str
    arguments: tuple[str, ...] = field(default_factory=tuple)


ETAPES: tuple[Etape, ...] = (
    Etape(
        nom="piezometrie",
        script=RACINE_PROJET / "src" / "etl" / "extract_piezometrie.py",
        sorties=(RACINE_PROJET / "data" / "raw" / "piezometrie" / "stations" / "stations_bretagne.json",),
        description="Stations et chroniques piézométriques (Hub'Eau)",
    ),
    Etape(
        nom="meteo",
        script=RACINE_PROJET / "src" / "etl" / "extract_meteo_avec_humidite.py",
        sorties=(RACINE_PROJET / "data" / "processed" / "meteo_historique_stations.parquet",),
        description="Météo et humidité du sol par station (Open-Meteo)",
    ),
    Etape(
        nom="bdlisa",
        script=RACINE_PROJET / "src" / "etl" / "extract_static.py",
        sorties=(RACINE_PROJET / "data" / "processed" / "contexte_bdlisa.parquet",),
        description="Entité hydrogéologique de chaque station (BDLISA v3)",
    ),
    Etape(
        nom="artificialisation",
        script=RACINE_PROJET / "src" / "etl" / "extract_land_cover.py",
        sorties=(RACINE_PROJET / "data" / "processed" / "artificialisation_bretagne.parquet",),
        description="Taux d'artificialisation par station (CORINE Land Cover)",
    ),
    Etape(
        nom="transform",
        script=RACINE_PROJET / "src" / "etl" / "transform.py",
        sorties=(RACINE_PROJET / "data" / "interim" / "dataset_base.parquet",),
        description="Tableau journalier continu par station",
    ),
    Etape(
        nom="variables",
        script=RACINE_PROJET / "src" / "features" / "build_features.py",
        sorties=(RACINE_PROJET / "data" / "processed" / "features.parquet",),
        description="Variables sans fuite et cibles J+7 à J+90",
    ),
)

NOMS_ETAPES = tuple(e.nom for e in ETAPES)
ETAPES_AVEC_MISE_A_JOUR = {"piezometrie", "meteo"}   # les deux sources qui changent dans le temps


class ErreurPipeline(RuntimeError):
    """Une étape a échoué, ou un fichier attendu est absent."""


# ============================================================
# 2. CHOIX DES ÉTAPES
# ============================================================

def selectionner_etapes(
    depuis: str | None = None,
    jusqu_a: str | None = None,
    sans_artificialisation: bool = False,
    etapes: tuple[Etape, ...] = ETAPES,
) -> list[Etape]:
    """Renvoie les étapes à lancer, dans l'ordre, entre `depuis` et `jusqu_a` inclus."""
    noms = [e.nom for e in etapes]
    for nom in (depuis, jusqu_a):
        if nom is not None and nom not in noms:
            raise ValueError(f"Étape inconnue : {nom}. Étapes possibles : {', '.join(noms)}")

    debut = noms.index(depuis) if depuis else 0
    fin = noms.index(jusqu_a) if jusqu_a else len(noms) - 1
    if debut > fin:
        raise ValueError(f"--depuis {depuis} vient après --jusqu-a {jusqu_a}.")

    choisies = list(etapes[debut:fin + 1])
    if sans_artificialisation:
        choisies = [e for e in choisies if e.nom != "artificialisation"]
    return choisies


def verifier_prerequis(
    choisies: list[Etape],
    sans_artificialisation: bool = False,
    etapes: tuple[Etape, ...] = ETAPES,
) -> None:
    """Quand on ne part pas du début, vérifie que les fichiers des étapes sautées existent déjà."""
    if not choisies:
        return
    premiere = [e.nom for e in etapes].index(choisies[0].nom)
    manquants = [
        sortie
        for etape in etapes[:premiere]
        if not (sans_artificialisation and etape.nom == "artificialisation")
        for sortie in etape.sorties
        if not sortie.exists()
    ]
    if manquants:
        liste = "\n  - ".join(str(m) for m in manquants)
        raise ErreurPipeline(
            f"Fichiers d'étapes précédentes introuvables :\n  - {liste}\nLancez la chaîne depuis le début."
        )


def construire_commande(etape: Etape, mise_a_jour: bool = False) -> list[str]:
    """Commande à lancer pour une étape, avec le même Python que celui du pipeline."""
    commande = [sys.executable, str(etape.script), *etape.arguments]
    if mise_a_jour and etape.nom in ETAPES_AVEC_MISE_A_JOUR:
        commande.append("--mise-a-jour")
    return commande


# ============================================================
# 3. EXÉCUTION
# ============================================================

def executer_etape(
    etape: Etape,
    mise_a_jour: bool = False,
    lanceur: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> float:
    """Lance une étape, vérifie son code de sortie et ses fichiers. Renvoie la durée en secondes."""
    if not etape.script.exists():
        raise ErreurPipeline(f"Script introuvable : {etape.script}")

    commande = construire_commande(etape, mise_a_jour)
    journal.info("▶ %s : %s", etape.nom, etape.description)
    debut = time.perf_counter()
    resultat = lanceur(commande, cwd=RACINE_PROJET, check=False)
    duree = time.perf_counter() - debut

    if resultat.returncode != 0:
        raise ErreurPipeline(f"L'étape « {etape.nom} » a échoué (code {resultat.returncode}). Voir le journal ci-dessus.")

    manquants = [s for s in etape.sorties if not s.exists()]
    if manquants:
        raise ErreurPipeline(f"L'étape « {etape.nom} » n'a pas produit : {', '.join(map(str, manquants))}")

    journal.info("✔ %s terminée en %.1f s", etape.nom, duree)
    return duree


def executer(
    choisies: list[Etape],
    mise_a_jour: bool = False,
    lanceur: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, float]:
    """Lance les étapes dans l'ordre et s'arrête à la première erreur."""
    durees: dict[str, float] = {}
    for etape in choisies:
        durees[etape.nom] = executer_etape(etape, mise_a_jour, lanceur)
    return durees


# ============================================================
# 4. JOURNAL ET LIGNE DE COMMANDE
# ============================================================

def configurer_journal(dossier: Path = DOSSIER_JOURNAUX) -> Path:
    """Écrit le journal à l'écran et dans logs/pipeline_AAAAMMJJ_HHMMSS.log."""
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(fichier, encoding="utf-8")],
    )
    return fichier


def lire_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chaîne de données AquaBreizh")
    parser.add_argument("--depuis", choices=NOMS_ETAPES, help="première étape à lancer")
    parser.add_argument("--jusqu-a", choices=NOMS_ETAPES, dest="jusqu_a", help="dernière étape à lancer")
    parser.add_argument("--mise-a-jour", action="store_true",
                        help="Hub'Eau : ajouter les nouvelles mesures ; Open-Meteo : retélécharger si la météo est ancienne")
    parser.add_argument("--sans-artificialisation", action="store_true",
                        help="sauter CORINE Land Cover (la colonne sera absente du tableau)")
    parser.add_argument("--liste", action="store_true", help="afficher les étapes prévues sans les lancer")
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    options = lire_arguments(arguments)
    choisies = selectionner_etapes(options.depuis, options.jusqu_a, options.sans_artificialisation)

    if options.liste:
        for numero, etape in enumerate(choisies, start=1):
            print(f"{numero}. {etape.nom:<18} {etape.description}")
        return 0

    fichier_journal = configurer_journal()
    journal.info("Étapes prévues : %s", " → ".join(e.nom for e in choisies))
    if options.sans_artificialisation:
        journal.warning("Artificialisation sautée : le groupe « statique » du benchmark n'aura pas ce taux.")

    try:
        verifier_prerequis(choisies, options.sans_artificialisation)
        durees = executer(choisies, options.mise_a_jour)
    except ErreurPipeline as erreur:
        journal.error("%s", erreur)
        journal.error("Chaîne arrêtée. Journal complet : %s", fichier_journal)
        return 1

    journal.info("Chaîne terminée en %.1f s. Journal : %s", sum(durees.values()), fichier_journal)
    return 0


if __name__ == "__main__":
    sys.exit(main())