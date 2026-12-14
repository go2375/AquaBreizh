"""Contrôle de l'état du service MLflow AquaBreizh (monitorage du service, C8).

Vérifie, en une commande :
1. la santé du service (/health, public) ;
2. la version installée (/version, avec authentification) ;
3. les métriques Prometheus exposées par MLflow (/metrics) : requêtes reçues,
   accès refusés (401, 403), erreurs serveur (5xx), temps de réponse moyen ;
4. la consommation du conteneur (docker stats), si Docker est disponible.

Utilisation (identifiants dans l'environnement, jamais dans la commande) :
    export MLFLOW_TRACKING_URI=http://localhost:5000
    export MLFLOW_TRACKING_USERNAME=admin
    read -s -p "Mot de passe admin : " MLFLOW_TRACKING_PASSWORD; export MLFLOW_TRACKING_PASSWORD; echo
    python3 scripts/surveiller_mlflow.py

Code de sortie : 0 si le service est en bonne santé, 1 sinon.
"""

import base64
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime

URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000").rstrip("/")
CONTENEUR = os.getenv("MLFLOW_CONTENEUR", "aquabreizh-mlflow")
SEUIL_ERREURS_5XX = 0.05      # au-delà de 5 % de réponses 5xx : alerte
SEUIL_LATENCE_S = 1.0         # au-delà d'une seconde en moyenne : alerte


def appeler(chemin, authentifier=False):
    requete = urllib.request.Request(URI + chemin)  # noqa: S310 (adresse du service, configurée)
    if authentifier:
        identifiants = f"{os.getenv('MLFLOW_TRACKING_USERNAME', '')}:{os.getenv('MLFLOW_TRACKING_PASSWORD', '')}"
        requete.add_header("Authorization", "Basic " + base64.b64encode(identifiants.encode()).decode())
    try:
        with urllib.request.urlopen(requete, timeout=5) as reponse:   # noqa: S310 (adresse locale connue)
            return reponse.status, reponse.read().decode()
    except urllib.error.HTTPError as erreur:
        return erreur.code, ""
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None, ""


def lire_metriques(texte):
    """Additionne les compteurs Prometheus de MLflow par code de réponse."""
    par_statut, somme_durees, nb_durees = {}, 0.0, 0.0
    for ligne in texte.splitlines():
        if m := re.match(r'mlflow_http_request_total\{.*status="(\d+)".*\} ([\d.e+]+)', ligne):
            par_statut[m[1]] = par_statut.get(m[1], 0) + float(m[2])
        elif m := re.match(r"mlflow_http_request_duration_seconds_sum\{.*\} ([\d.e+]+)", ligne):
            somme_durees += float(m[1])
        elif m := re.match(r"mlflow_http_request_duration_seconds_count\{.*\} ([\d.e+]+)", ligne):
            nb_durees += float(m[1])
    total = sum(par_statut.values())
    return {
        "requetes": int(total),
        "refusees_401_403": int(par_statut.get("401", 0) + par_statut.get("403", 0)),
        "erreurs_5xx": int(sum(v for s, v in par_statut.items() if s.startswith("5"))),
        "latence_moyenne_s": somme_durees / nb_durees if nb_durees else None,
    }


def consommation_conteneur():
    try:
        sortie = subprocess.run(  # noqa: S603, S607
            ["docker", "stats", CONTENEUR, "--no-stream", "--format", "{{.CPUPerc}} CPU, {{.MemUsage}} mémoire"],  # noqa: S607
            capture_output=True, text=True, timeout=20, check=True)
        return sortie.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "non disponible (Docker absent ou conteneur arrêté)"


def main():
    print(f"Contrôle du service MLflow – {datetime.now():%d/%m/%Y %H:%M:%S} – {URI}")
    alertes = []

    statut, corps = appeler("/health")
    sante = statut == 200 and corps.strip() == "OK"
    print(f"- Santé (/health) : {'OK' if sante else f'ÉCHEC (réponse : {statut})'}")
    if not sante:
        alertes.append("service injoignable ou en erreur")

    statut, version = appeler("/version", authentifier=True)
    print(f"- Version : {version.strip() if statut == 200 else f'non lue (réponse : {statut})'}")

    statut, texte = appeler("/metrics", authentifier=True)
    if statut == 200:
        m = lire_metriques(texte)
        latence = f"{m['latence_moyenne_s']:.3f} s" if m["latence_moyenne_s"] is not None else "—"
        print(f"- Requêtes reçues depuis le démarrage : {m['requetes']}")
        print(f"- Accès refusés (401, 403) : {m['refusees_401_403']}")
        print(f"- Erreurs serveur (5xx) : {m['erreurs_5xx']}")
        print(f"- Temps de réponse moyen : {latence}")
        if m["requetes"] and m["erreurs_5xx"] / m["requetes"] > SEUIL_ERREURS_5XX:
            alertes.append(f"plus de {SEUIL_ERREURS_5XX:.0%} d'erreurs serveur")
        if m["latence_moyenne_s"] and m["latence_moyenne_s"] > SEUIL_LATENCE_S:
            alertes.append(f"temps de réponse moyen au-dessus de {SEUIL_LATENCE_S} s")
    else:
        print(f"- Métriques (/metrics) : non lues (réponse : {statut}) ; vérifier les identifiants admin")

    print(f"- Consommation du conteneur : {consommation_conteneur()}")
    print("Résultat : " + ("ALERTE – " + " ; ".join(alertes) if alertes else "service en bonne santé"))
    return 1 if alertes else 0


if __name__ == "__main__":
    sys.exit(main())