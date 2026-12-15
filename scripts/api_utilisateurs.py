"""Gère les comptes de l'API AquaBreizh (fichier config/api_utilisateurs.json, hors de Git).

Le mot de passe est saisi sans s'afficher, puis seul son hachage bcrypt est enregistré.

    python3 scripts/api_utilisateurs.py ajouter jean.depuis consultation
    python3 scripts/api_utilisateurs.py ajouter admin.api admin
    python3 scripts/api_utilisateurs.py supprimer jean.depuis
    python3 scripts/api_utilisateurs.py lister
"""

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from api.securite import ROLES, hacher_mot_de_passe  # noqa: E402

FICHIER = Path(os.getenv("API_FICHIER_UTILISATEURS", RACINE / "config" / "api_utilisateurs.json"))
LONGUEUR_MIN = 12


def lire():
    return json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}


def ecrire(comptes):
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    FICHIER.write_text(json.dumps(comptes, ensure_ascii=False, indent=2), encoding="utf-8")
    FICHIER.chmod(0o600)   # lisible par son propriétaire seulement


def main():
    parser = argparse.ArgumentParser(description="Comptes de l'API AquaBreizh")
    sous = parser.add_subparsers(dest="action", required=True)
    ajout = sous.add_parser("ajouter", help="ajouter un compte ou changer son mot de passe")
    ajout.add_argument("nom")
    ajout.add_argument("role", choices=ROLES)
    sous.add_parser("supprimer").add_argument("nom")
    sous.add_parser("lister")
    args = parser.parse_args()

    comptes = lire()
    if args.action == "lister":
        for nom, compte in sorted(comptes.items()):
            print(f"{nom} : {compte['role']}")
        return 0
    if args.action == "supprimer":
        if comptes.pop(args.nom, None) is None:
            print(f"Compte inconnu : {args.nom}")
            return 1
        ecrire(comptes)
        print(f"Compte supprimé : {args.nom}")
        return 0
    mot_de_passe = getpass.getpass(f"Mot de passe de {args.nom} : ")
    if len(mot_de_passe) < LONGUEUR_MIN:
        print(f"Refusé : au moins {LONGUEUR_MIN} caractères.")
        return 1
    if getpass.getpass("Confirmer : ") != mot_de_passe:
        print("Refusé : les deux saisies diffèrent.")
        return 1
    comptes[args.nom] = {"hash": hacher_mot_de_passe(mot_de_passe), "role": args.role}
    ecrire(comptes)
    print(f"Compte enregistré : {args.nom} ({args.role}) dans {FICHIER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())