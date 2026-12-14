"""Crée les comptes MLflow d'AquaBreizh et leurs droits (C8).

Les mots de passe sont demandés au clavier : ils ne sont écrits ni dans le code, ni dans Git.

Utilisation :
    export MLFLOW_TRACKING_URI=http://localhost:5000
    export MLFLOW_TRACKING_USERNAME=admin
    read -s -p "Mot de passe admin : " MLFLOW_TRACKING_PASSWORD; export MLFLOW_TRACKING_PASSWORD; echo
    python scripts/mlflow_comptes.py
"""

import getpass
import os

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.server import get_app_client

EXPERIENCE = "aquabreizh-niveaux-nappes"
MODELES_ENREGISTRES = ["aquabreizh-retenu", "aquabreizh-secours"]

# Politique d'accès : profil -> (comptes, droit sur l'expérience)
PROFILS = {
    "data_scientists": (["jean.depuis", "ds.coequipier1", "ds.coequipier2"], "EDIT"),
    "compte_service_ci": (["ci.aquabreizh"], "EDIT"),
    "lecteurs": (["lecteur.brgm"], "READ"),
}
LONGUEUR_MIN = 12


def demander_mot_de_passe(compte):
    while True:
        mot_de_passe = getpass.getpass(f"Mot de passe pour {compte} (12 caractères min.) : ")
        if len(mot_de_passe) >= LONGUEUR_MIN and mot_de_passe == getpass.getpass("Confirmer : "):
            return mot_de_passe
        print("Trop court ou différent, recommencez.")


def creer_compte(auth, compte):
    try:
        auth.get_user(compte)
        print(f"- {compte} existe déjà")
    except MlflowException:
        auth.create_user(compte, demander_mot_de_passe(compte))
        print(f"- {compte} créé")


def donner_droit(auth, id_experience, compte, droit):
    try:
        auth.create_experiment_permission(id_experience, compte, droit)
    except MlflowException:          # le droit existe déjà : on le met à jour
        auth.update_experiment_permission(id_experience, compte, droit)
    print(f"  {compte} : {droit} sur « {EXPERIENCE} »")


def droit_sur_modele(auth, nom_modele, compte, droit):
    try:
        auth.create_registered_model_permission(nom_modele, compte, droit)
    except MlflowException:          # le droit existe déjà : on le met à jour
        auth.update_registered_model_permission(nom_modele, compte, droit)
    print(f"  {compte} : {droit} sur le modèle « {nom_modele} »")


def main():
    uri = os.environ["MLFLOW_TRACKING_URI"]
    auth = get_app_client("basic-auth", tracking_uri=uri)
    client = MlflowClient(tracking_uri=uri)

    experience = client.get_experiment_by_name(EXPERIENCE)
    id_experience = experience.experiment_id if experience else client.create_experiment(EXPERIENCE)
    print(f"Expérience « {EXPERIENCE} » : id {id_experience}")

    for nom_modele in MODELES_ENREGISTRES:
        try:
            client.create_registered_model(nom_modele)
            print(f"Modèle enregistré « {nom_modele} » créé")
        except MlflowException:
            print(f"Modèle enregistré « {nom_modele} » existe déjà")

    for profil, (comptes, droit) in PROFILS.items():
        print(f"Profil {profil} ({droit})")
        for compte in comptes:
            creer_compte(auth, compte)
            donner_droit(auth, id_experience, compte, droit)
            for nom_modele in MODELES_ENREGISTRES:
                droit_sur_modele(auth, nom_modele, compte, droit)


if __name__ == "__main__":
    main()