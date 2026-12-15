"""Remplace les mots de passe de comptes MLflow par de nouveaux mots de passe aléatoires.

- Les identifiants admin sont lus dans l'environnement (MLFLOW_TRACKING_USERNAME / _PASSWORD),
  ou demandés sans s'afficher.
- Chaque nouveau mot de passe est généré avec le module secrets, envoyé au serveur, puis vérifié
  (connexion avec le nouveau mot de passe : 200 attendu).

    python3 scripts/mlflow_changer_mdp.py jean.depuis ds.coequipier1 ds.coequipier2 ci.aquabreizh lecteur.brgm
"""

import argparse
import base64
import getpass
import json
import os
import secrets
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000").rstrip("/")
FICHIER_SORTIE = Path.home() / "mots_de_passe_mlflow_a_ranger.txt"   # hors du dépôt Git


def requete(methode, chemin, compte, mot_de_passe, corps=None):
    """Envoie une requête authentifiée ; renvoie le code HTTP."""
    donnees = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(f"{URI}{chemin}", data=donnees, method=methode)  # noqa: S310 (http/https vérifié)
    jeton = base64.b64encode(f"{compte}:{mot_de_passe}".encode()).decode()
    req.add_header("Authorization", f"Basic {jeton}")
    if donnees is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as reponse:   # noqa: S310 (adresse du serveur MLflow configurée)
            return reponse.status
    except urllib.error.HTTPError as erreur:
        return erreur.code


def main():
    parser = argparse.ArgumentParser(description="Remplacer des mots de passe MLflow")
    parser.add_argument("comptes", nargs="+", help="noms des comptes à changer")
    comptes = parser.parse_args().comptes
    if not URI.startswith(("http://", "https://")):
        print(f"Adresse MLflow invalide : {URI}")
        return 1

    admin = os.getenv("MLFLOW_TRACKING_USERNAME") or input("Compte admin : ")
    mdp_admin = os.getenv("MLFLOW_TRACKING_PASSWORD") or getpass.getpass("Mot de passe admin : ")
    if requete("GET", "/version", admin, mdp_admin) != 200:
        print("Connexion admin refusée : vérifiez le compte et le mot de passe admin.")
        return 1
    if admin in comptes:
        print("Changez le mot de passe admin à part (config/mlflow_auth.ini et .env) : il est retiré de la liste.")
        comptes = [c for c in comptes if c != admin]

    nouveaux, echecs = {}, []
    for compte in comptes:
        mot_de_passe = secrets.token_urlsafe(18)
        code = requete("PATCH", "/api/2.0/mlflow/users/update-password", admin, mdp_admin,
                       {"username": compte, "password": mot_de_passe})
        verification = requete("GET", "/version", compte, mot_de_passe) if code == 200 else None
        if code == 200 and verification == 200:
            nouveaux[compte] = mot_de_passe
            print(f"{compte} : mot de passe remplacé et vérifié")
        else:
            echecs.append(compte)
            print(f"{compte} : ÉCHEC (changement {code}, vérification {verification})")

    if nouveaux:
        horodatage = datetime.now().strftime("%Y-%m-%d %H:%M")
        lignes = [f"# MLflow AquaBreizh - nouveaux mots de passe du {horodatage}",
                  "# À recopier dans le gestionnaire de mots de passe, puis SUPPRIMER ce fichier.",
                  *(f"{c} : {m}" for c, m in nouveaux.items())]
        FICHIER_SORTIE.touch(mode=0o600, exist_ok=True)
        FICHIER_SORTIE.chmod(0o600)
        with FICHIER_SORTIE.open("a", encoding="utf-8") as f:
            f.write("\n".join(lignes) + "\n")
        print(f"\n{len(nouveaux)} mot(s) de passe écrit(s) dans {FICHIER_SORTIE} (lisible par vous seule).")
        print("Recopiez-les dans votre gestionnaire, puis : rm " + str(FICHIER_SORTIE))
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())