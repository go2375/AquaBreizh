"""Réglages de l'API AquaBreizh, lus dans les variables d'environnement (fichier .env).

Aucun secret n'est écrit dans le code : la clé de signature des jetons vient de API_SECRET_JWT.
L'API refuse de démarrer si cette clé manque ou est trop courte.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from models import config

VERSION_API = "1.0.0"
LONGUEUR_MIN_SECRET = 32


class ConfigurationInvalide(RuntimeError):
    """Réglage absent ou dangereux : l'API ne doit pas démarrer."""


def _liste(valeur):
    return [v.strip() for v in valeur.split(",") if v.strip()]


@dataclass(frozen=True)
class Parametres:
    secret_jwt: str
    duree_jeton_minutes: int = 30
    fichier_utilisateurs: Path = config.RACINE_PROJET / "config" / "api_utilisateurs.json"
    dossier_modele: Path = config.DOSSIER_MODELES / "retenu"
    fichier_features: Path = config.FICHIER_FEATURES
    limite_par_minute: int = 60              # requêtes par compte et par minute
    limite_connexion_par_minute: int = 5     # tentatives de connexion par adresse et par minute
    origines_cors: list = field(default_factory=lambda: ["http://localhost:8501"])
    docs_actives: bool = True                # /docs et /openapi.json ; à couper en production

    def __post_init__(self):
        if not self.secret_jwt or len(self.secret_jwt) < LONGUEUR_MIN_SECRET:
            raise ConfigurationInvalide(
                f"API_SECRET_JWT absente ou trop courte (au moins {LONGUEUR_MIN_SECRET} caractères)")
        if self.duree_jeton_minutes <= 0:
            raise ConfigurationInvalide("API_DUREE_JETON_MINUTES doit être positive")

    @classmethod
    def depuis_environnement(cls):
        return cls(
            secret_jwt=os.getenv("API_SECRET_JWT", ""),
            duree_jeton_minutes=int(os.getenv("API_DUREE_JETON_MINUTES", "30")),
            fichier_utilisateurs=Path(os.getenv("API_FICHIER_UTILISATEURS",
                                                config.RACINE_PROJET / "config" / "api_utilisateurs.json")),
            dossier_modele=Path(os.getenv("API_DOSSIER_MODELE", config.DOSSIER_MODELES / "retenu")),
            fichier_features=Path(os.getenv("AQUABREIZH_FEATURES", config.FICHIER_FEATURES)),
            limite_par_minute=int(os.getenv("API_LIMITE_PAR_MINUTE", "60")),
            limite_connexion_par_minute=int(os.getenv("API_LIMITE_CONNEXION_PAR_MINUTE", "5")),
            origines_cors=_liste(os.getenv("API_ORIGINES_CORS", "http://localhost:8501")),
            docs_actives=os.getenv("API_DOCS_ACTIVES", "true").lower() == "true",
        )