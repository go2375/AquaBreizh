"""
AquaBreizh - Contexte hydrogéologique BDLISA de chaque station.

Source : BDLISA version 3 (Base de données des limites des systèmes aquifères),
couche ENTITES_NIVEAU3_ORDRES, fichier à télécharger à la main depuis
bdlisa.eaufrance.fr et à placer dans data/raw/bdlisa/.

Chaque station piézométrique est rattachée à l'entité hydrogéologique
(le polygone BDLISA) qui la contient. On obtient ainsi le type de milieu
(socle, sédimentaire, etc.), utile pour évaluer le modèle par type d'aquifère
et testé comme variable par ablation dans le benchmark.

Sortie : data/processed/contexte_bdlisa.parquet, une ligne par station.
"""

import json
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

journal = logging.getLogger("aquabreizh.bdlisa")


# ============================================================
# 1. PARAMÈTRES
# ============================================================

RACINE_PROJET = Path(__file__).resolve().parents[2]
FICHIER_STATIONS = RACINE_PROJET / "data" / "raw" / "piezometrie" / "stations" / "stations_bretagne.json"
FICHIER_BDLISA = RACINE_PROJET / "data" / "raw" / "bdlisa" / "BDLISA_V3.sqlite"
COUCHE_BDLISA = "ENTITES_NIVEAU3_ORDRES"
FICHIER_SORTIE = RACINE_PROJET / "data" / "processed" / "contexte_bdlisa.parquet"

COLONNES_BDLISA = ["CodeEH", "libelleeh", "niveaueh", "natureeh", "milieueh", "themeeh"]
NATURES_NIVEAU3_VALIDES = {5, 6, 7}

# Cadre large autour de la Bretagne, en degrés (WGS84). Une station hors de ce
# cadre signale presque toujours des coordonnées inversées ou dans un autre système.
CADRE_BRETAGNE = {"longitude": (-5.6, -0.9), "latitude": (47.2, 49.0)}


# ============================================================
# 2. STATIONS
# ============================================================

def charger_stations(chemin: Path = FICHIER_STATIONS) -> pd.DataFrame:
    """Lit les stations : code BSS et coordonnées (x = longitude, y = latitude)."""
    stations = pd.DataFrame(json.loads(chemin.read_text(encoding="utf-8"))["data"])
    journal.info("Stations chargées : %d", len(stations))
    return stations[["code_bss", "x", "y"]].rename(columns={"x": "longitude", "y": "latitude"})


def verifier_coordonnees(stations: pd.DataFrame) -> None:
    """Arrête le programme si des coordonnées sortent de la Bretagne.

    C'est le symptôme typique d'une longitude et d'une latitude inversées,
    ou de coordonnées en Lambert 93 lues comme des degrés.
    """
    (lon_min, lon_max), (lat_min, lat_max) = CADRE_BRETAGNE["longitude"], CADRE_BRETAGNE["latitude"]
    connues = stations.dropna(subset=["longitude", "latitude"])
    hors_cadre = connues[~connues["longitude"].between(lon_min, lon_max) | ~connues["latitude"].between(lat_min, lat_max)]
    if not hors_cadre.empty:
        raise ValueError(f"Coordonnées hors de la Bretagne (inversées ?) :\n{hors_cadre.to_string(index=False)}")


def creer_points(stations: pd.DataFrame) -> gpd.GeoDataFrame:
    """Transforme les stations ayant des coordonnées en points géographiques (WGS84)."""
    connues = stations.dropna(subset=["longitude", "latitude"])
    manquantes = len(stations) - len(connues)
    if manquantes:
        journal.warning("%d station(s) sans coordonnées : elles resteront sans entité BDLISA.", manquantes)
    return gpd.GeoDataFrame(
        connues[["code_bss"]],
        geometry=[Point(lon, lat) for lon, lat in zip(connues["longitude"], connues["latitude"])],
        crs="EPSG:4326",
    )


# ============================================================
# 3. BDLISA ET RATTACHEMENT
# ============================================================

def charger_bdlisa(chemin: Path = FICHIER_BDLISA) -> gpd.GeoDataFrame:
    """Lit la couche BDLISA de niveau 3."""
    if not chemin.exists():
        raise FileNotFoundError(f"BDLISA introuvable : {chemin}. À télécharger depuis bdlisa.eaufrance.fr.")
    bdlisa = gpd.read_file(chemin, layer=COUCHE_BDLISA)
    journal.info("Entités BDLISA : %d, projection : %s", len(bdlisa), bdlisa.crs)
    journal.info("Colonnes BDLISA : %s", list(bdlisa.columns))
    return bdlisa


def colonne_ordre(bdlisa: gpd.GeoDataFrame) -> str | None:
    """Repère une éventuelle colonne d'ordre de superposition des aquifères."""
    return next((c for c in bdlisa.columns if c.lower().startswith("ordre")), None)


def rattacher_bdlisa(points: gpd.GeoDataFrame, bdlisa: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Associe chaque station à l'entité BDLISA qui la contient.

    - predicate="intersects" plutôt que "within" : un point situé exactement
      sur une limite entre deux entités est quand même rattaché ;
    - si une station touche plusieurs entités (aquifères superposés ou limites
      communes), on garde une seule entité selon une règle fixe : la plus
      proche de la surface si une colonne d'ordre existe, sinon le plus petit
      CodeEH. Le nombre d'entités trouvées est gardé dans nb_entites_bdlisa.
    """
    if bdlisa.crs is None:
        raise ValueError(f"Projection absente de la couche {COUCHE_BDLISA} (attendu : EPSG:2154).")

    resultat = gpd.sjoin(points.to_crs(bdlisa.crs), bdlisa, how="left", predicate="intersects")
    resultat["nb_entites_bdlisa"] = resultat.groupby("code_bss")["CodeEH"].transform("count")

    multiples = resultat.loc[resultat["nb_entites_bdlisa"] > 1, "code_bss"].unique()
    if len(multiples):
        journal.warning("%d station(s) rattachée(s) à plusieurs entités : %s", len(multiples), list(multiples))

    ordre = colonne_ordre(bdlisa)
    tri = ["code_bss"] + ([ordre] if ordre else []) + ["CodeEH"]
    return resultat.sort_values(tri, na_position="last").drop_duplicates(subset="code_bss", keep="first")


def preparer_sortie(stations: pd.DataFrame, rattachees: gpd.GeoDataFrame) -> pd.DataFrame:
    """Une ligne par station, y compris celles sans coordonnées ou sans entité."""
    colonnes = ["code_bss", *[c for c in COLONNES_BDLISA if c in rattachees.columns], "nb_entites_bdlisa"]
    sortie = stations[["code_bss"]].merge(pd.DataFrame(rattachees[colonnes]), on="code_bss", how="left")
    sortie["nb_entites_bdlisa"] = sortie["nb_entites_bdlisa"].fillna(0).astype(int)

    if "natureeh" in sortie.columns:
        nature = sortie["natureeh"].dropna()
        invalides = sortie.loc[nature.index[~nature.isin(NATURES_NIVEAU3_VALIDES)]]
        if not invalides.empty:
            journal.warning("Code natureeh hors de la nomenclature du niveau 3 (5, 6, 7) :\n%s",
                            invalides[["code_bss", "natureeh", "libelleeh"]].to_string(index=False))
    return sortie


# ============================================================
# 4. PROGRAMME PRINCIPAL
# ============================================================

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stations = charger_stations()
    verifier_coordonnees(stations)
    sortie = preparer_sortie(stations, rattacher_bdlisa(creer_points(stations), charger_bdlisa()))

    FICHIER_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_parquet(FICHIER_SORTIE, index=False)

    rattachees = sortie["CodeEH"].notna().sum()
    journal.info("Stations : %d, rattachées : %d (%.1f %%), sans entité : %d",
                 len(sortie), rattachees, 100 * rattachees / max(len(sortie), 1), len(sortie) - rattachees)
    journal.info("Fichier créé : %s", FICHIER_SORTIE)


if __name__ == "__main__":
    main()