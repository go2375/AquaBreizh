"""Authentification et autorisation de l'API : mots de passe hachés, jetons JWT, rôles, limite de débit.

- Les comptes sont dans un fichier JSON hors de Git (config/api_utilisateurs.json) :
  {"jean.depuis": {"hash": "<bcrypt>", "role": "consultation"}, ...}
  Les mots de passe n'y sont jamais en clair (bcrypt).
- /v1/auth/jeton échange nom + mot de passe contre un jeton JWT signé, qui expire.
- Chaque route protégée lit le jeton dans l'en-tête « Authorization: Bearer <jeton> ».
- Deux rôles : « consultation » (prévisions) et « admin » (en plus : recharger le modèle).
"""

import json
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

ROLES = ("consultation", "admin")
ALGORITHME = "HS256"
# Hachage factice : on vérifie quand même un mot de passe si le compte n'existe pas,
# pour que la durée de réponse ne révèle pas quels comptes existent.
_HASH_FACTICE = bcrypt.hashpw(b"compte-inexistant", bcrypt.gensalt()).decode()

schema_oauth2 = OAuth2PasswordBearer(tokenUrl="/v1/auth/jeton", auto_error=False)


# ---------- mots de passe ----------
def hacher_mot_de_passe(mot_de_passe):
    return bcrypt.hashpw(mot_de_passe.encode(), bcrypt.gensalt()).decode()


def verifier_mot_de_passe(mot_de_passe, hachage):
    return bcrypt.checkpw(mot_de_passe.encode(), hachage.encode())


def charger_utilisateurs(fichier):
    """Lit le fichier des comptes ; un fichier absent donne une liste vide (personne ne peut se connecter)."""
    try:
        comptes = json.loads(fichier.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    for nom, compte in comptes.items():
        if compte.get("role") not in ROLES or not compte.get("hash"):
            raise ValueError(f"Compte « {nom} » mal défini dans {fichier}")
    return comptes


def authentifier(utilisateurs, nom, mot_de_passe):
    """Renvoie le compte si nom et mot de passe sont bons, sinon None."""
    compte = utilisateurs.get(nom)
    bon = verifier_mot_de_passe(mot_de_passe, compte["hash"] if compte else _HASH_FACTICE)
    return compte if (compte and bon) else None


# ---------- jetons JWT ----------
def creer_jeton(nom, role, secret, duree_minutes):
    maintenant = datetime.now(timezone.utc)
    contenu = {"sub": nom, "role": role, "iat": maintenant, "exp": maintenant + timedelta(minutes=duree_minutes)}
    return jwt.encode(contenu, secret, algorithm=ALGORITHME)


def erreur_401(detail):
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def utilisateur_courant(request: Request, jeton: Annotated[str | None, Depends(schema_oauth2)]):
    """Dépendance des routes protégées : vérifie le jeton et renvoie {"nom", "role"}."""
    if not jeton:
        raise erreur_401("Authentification requise")
    try:
        contenu = jwt.decode(jeton, request.app.state.parametres.secret_jwt, algorithms=[ALGORITHME],
                             options={"require": ["exp", "sub", "role"]})
    except jwt.ExpiredSignatureError:
        raise erreur_401("Jeton expiré") from None
    except jwt.InvalidTokenError:
        raise erreur_401("Jeton invalide") from None
    if contenu["role"] not in ROLES:
        raise erreur_401("Jeton invalide")
    utilisateur = {"nom": contenu["sub"], "role": contenu["role"]}
    request.state.utilisateur = utilisateur["nom"]
    limiter(request, f"compte:{utilisateur['nom']}", request.app.state.parametres.limite_par_minute)
    return utilisateur


def exiger_admin(utilisateur: Annotated[dict, Depends(utilisateur_courant)]):
    """Dépendance des routes d'administration : 403 si le compte n'est pas admin."""
    if utilisateur["role"] != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Droit insuffisant")
    return utilisateur


# ---------- limite de débit ----------
class LimiteurDebit:
    """Fenêtre glissante d'une minute : au plus `limite` requêtes par clé (compte ou adresse)."""

    def __init__(self, fenetre_secondes=60):
        self.fenetre = fenetre_secondes
        self.appels = defaultdict(deque)
        self.verrou = threading.Lock()

    def autoriser(self, cle, limite):
        maintenant = time.monotonic()
        with self.verrou:
            appels = self.appels[cle]
            while appels and maintenant - appels[0] > self.fenetre:
                appels.popleft()
            if len(appels) >= limite:
                return False
            appels.append(maintenant)
            return True


def limiter(request, cle, limite):
    if not request.app.state.limiteur.autoriser(cle, limite):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail="Trop de requêtes, réessayez plus tard",
                            headers={"Retry-After": "60"})