"""Vérifie que la chaîne respecte le découpage apprentissage / validation / test.

Quatre contrôles :
  1. le code   : config, donnees, modele et pipeline utilisent bien les trois périodes ;
  2. les données : pour chaque horizon, les trois périodes se suivent sans chevauchement ni fuite ;
  3. le modèle enregistré : il garde le nombre d'arbres choisi par la validation ;
  4. le rapport : il affiche la validation ET le test.

Lancement (depuis la racine du projet) :
    python3 scripts/verifier_decoupage.py
    python3 scripts/verifier_decoupage.py --donnees data/echantillon/features_echantillon.parquet
Code de sortie : 0 si tout est conforme, 1 sinon.
"""
import argparse
import inspect
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

import pandas as pd  # noqa: E402

from models import config, donnees, modele, pipeline  # noqa: E402

erreurs = []


def controle(condition, message):
    """Affiche OK ou ÉCHEC, et garde la liste des échecs."""
    print(f"  [{'OK' if condition else 'ÉCHEC'}] {message}")
    if not condition:
        erreurs.append(message)


def verifier_code():
    print("\n1. Le code")
    controle(getattr(config, "DUREE_VALIDATION_JOURS", 0) > 0, "config : DUREE_VALIDATION_JOURS existe")
    controle(getattr(config, "DUREE_TEST_JOURS", 0) > 0, "config : DUREE_TEST_JOURS existe")
    controle(getattr(config, "ARRET_PRECOCE_TOURS", 0) > 0, "config : ARRET_PRECOCE_TOURS existe")
    controle(hasattr(donnees, "decouper_temporel"), "donnees : decouper_temporel existe")
    controle(not hasattr(donnees, "decouper_controle"), "donnees : l'ancien decouper_controle a disparu")
    signature = inspect.signature(modele.ModeleNappe.entrainer).parameters
    controle("validation_par_horizon" in signature, "modele : entrainer accepte une validation (arrêt précoce)")
    controle("arbres_par_horizon" in signature, "modele : entrainer accepte le nombre d'arbres retenu")
    source_controle = inspect.getsource(pipeline.controler_configuration)
    controle("decouper_temporel" in source_controle, "pipeline : le contrôle découpe en trois périodes")
    controle("validation_par_horizon=" in source_controle, "pipeline : la validation sert à l'arrêt précoce")
    controle("regle_tenue(ev" in source_controle and "test[H]" in source_controle,
             "pipeline : la règle de réussite est appliquée au test")
    controle('df["date"] <= debut_validation' in source_controle,
             "pipeline : les seuils de régime sont appris sur l'apprentissage seul")
    controle("arbres_par_horizon" in inspect.getsource(pipeline.entrainer_production),
             "pipeline : le réentraînement final reprend le nombre d'arbres de la validation")


def verifier_donnees(chemin):
    print(f"\n2. Les données ({chemin})")
    df = donnees.charger(chemin)
    fin = pd.Timestamp(df["date"].max())
    debut_validation, debut_test = donnees.bornes_periodes(fin)
    print(f"  Dernière date : {fin.date()} | début validation : {debut_validation.date()} "
          f"| début test : {debut_test.date()}")
    for H in config.HORIZONS_JOURS:
        a, v, t = donnees.decouper_temporel(donnees.lignes_horizon(df, H), fin)
        print(f"  J+{H} : apprentissage {len(a):>7} lignes ({a['date'].min().date()} → {a['date'].max().date()}) | "
              f"validation {len(v):>6} ({v['date'].min().date()} → {v['date'].max().date()}) | "
              f"test {len(t):>6} ({t['date'].min().date()} → {t['date'].max().date()})")
        controle(len(a) and len(v) and len(t), f"J+{H} : les trois périodes ne sont pas vides")
        controle(a["date_cible"].max() <= debut_validation,
                 f"J+{H} : aucune cible d'apprentissage dans la validation (pas de fuite)")
        controle(v["date"].min() > debut_validation and v["date_cible"].max() <= debut_test,
                 f"J+{H} : la validation reste entre ses deux bornes")
        controle(t["date"].min() > debut_test, f"J+{H} : le test ne contient que les derniers jours")
        communs = set(a.index) & set(v.index) | set(a.index) & set(t.index) | set(v.index) & set(t.index)
        controle(not communs, f"J+{H} : aucune ligne n'est dans deux périodes à la fois")


def verifier_modeles():
    print("\n3. Les modèles enregistrés")
    for nom in config.CONFIGURATIONS:
        fichier = config.DOSSIER_MODELES / nom / "metadata.json"
        if not fichier.exists():
            print(f"  [--] {nom} : pas encore entraîné ({fichier})")
            continue
        meta = json.loads(fichier.read_text(encoding="utf-8"))
        arbres = meta.get("arbres_par_horizon", {})
        maximum = config.PARAMETRES_XGB["n_estimators"]
        controle(len(arbres) == len(config.HORIZONS_JOURS),
                 f"{nom} : nombre d'arbres retenu par horizon : {arbres}")
        controle(all(0 < int(n) <= maximum for n in arbres.values()),
                 f"{nom} : chaque nombre d'arbres est entre 1 et {maximum}")
        controle("validation" in meta and "test" in meta, f"{nom} : scores de validation et de test enregistrés")


def verifier_rapport():
    print("\n4. Le rapport")
    fichier = config.DOSSIER_RAPPORTS / "rapport.md"
    if not fichier.exists():
        print(f"  [--] pas encore de rapport ({fichier})")
        return
    texte = fichier.read_text(encoding="utf-8")
    controle("Gain validation" in texte and "Gain test" in texte, "rapport : validation et test affichés")
    controle("Arbres" in texte, "rapport : nombre d'arbres affiché")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--donnees", type=Path, default=config.FICHIER_FEATURES)
    chemin = parser.parse_args().donnees
    verifier_code()
    verifier_donnees(chemin)
    verifier_modeles()
    verifier_rapport()
    if erreurs:
        print(f"\nRÉSULTAT : {len(erreurs)} point(s) non conforme(s).")
        return 1
    print("\nRÉSULTAT : le découpage apprentissage / validation / test est respecté.")
    return 0


if __name__ == "__main__":
    sys.exit(main())