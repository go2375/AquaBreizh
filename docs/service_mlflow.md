# Service MLflow AquaBreizh : documentation technique

Version du document : 14 décembre 2026. Service décrit : MLflow 3.10.1 avec authentification, déployé par Docker Compose.

Ce document s'adresse à l'équipe AquaBreizh (data scientists, intégration continue) et au commanditaire (BRGM). Il décrit comment installer le service, y accéder, le tester, ce qu'il échange avec les autres briques et comment le surveiller.

## Sommaire

1. Présentation du service
2. Installation
3. Accès, comptes et droits
4. Tests de bon fonctionnement
5. Dépendances et interconnexions
6. Données stockées
7. Monitorage
8. Limites connues et évolutions prévues

## 1. Présentation du service

MLflow est le service de suivi des modèles d'AquaBreizh. Il conserve, pour chaque entraînement du modèle de prévision des nappes du Pays de Brest :

- les paramètres utilisés (réglages XGBoost, durées de validation et de test, nombre d'arbres retenu) ;
- les métriques de validation et de test (erreur moyenne, gain sur la persistance, couverture de la fourchette à 90 %) ;
- les fichiers produits (rapport d'évaluation, modèle, explications SHAP) ;
- le registre des modèles : chaque modèle validé y reçoit un numéro de version et l'alias « candidat ».

Pourquoi MLflow : outil libre et auto-hébergé, standard du suivi d'expériences, avec un registre de modèles et une authentification intégrée. Les données restent sur l'infrastructure du projet. Le choix est justifié dans le benchmark des services.

| Élément | Valeur |
|---|---|
| Logiciel | MLflow 3.10.1, image officielle `ghcr.io/mlflow/mlflow:v3.10.1` |
| Authentification | `mlflow[auth]==3.10.1`, option `--app-name basic-auth` |
| Adresse | `http://localhost:5000`, accessible depuis la machine hôte uniquement (`127.0.0.1`) |
| Base de suivi | SQLite, fichier `/mlflow/mlflow.db` dans le conteneur |
| Fichiers (artefacts) | dossier `/mlflow/artefacts` dans le conteneur |
| Persistance | volume Docker `mlflow_donnees` |
| Nom du service / du conteneur | `mlflow` / `aquabreizh-mlflow` |

## 2. Installation

### 2.1 Prérequis

- Docker et Docker Compose (testé avec Docker Compose v5.7.2 sous WSL Ubuntu 24.04) ;
- le dépôt AquaBreizh cloné ;
- environ 1 Go de mémoire libre pour le service.

### 2.2 Fichiers du dépôt

| Fichier | Rôle | Dans Git ? |
|---|---|---|
| `docker/Dockerfile.mlflow` | image : MLflow 3.10.1, module d'authentification, exportateur Prometheus | oui |
| `docker-compose.yml` | lancement : port, volume, variables, contrôle de santé, journaux | oui |
| `config/mlflow_auth.ini` | réglages de l'authentification et compte administrateur | **non** (secret) |
| `.env` | clé secrète du serveur et identifiants personnels | **non** (secret) |
| `scripts/mlflow_comptes.py` | création des comptes et des droits | oui |
| `scripts/surveiller_mlflow.py` | bilan de santé du service | oui |

`.env` et `config/mlflow_auth.ini` sont listés dans `.gitignore`. Leur contenu n'est jamais écrit dans la documentation, ni dans un ticket ou un message.

### 2.3 Préparer les secrets (une seule fois)

1. Créer `config/mlflow_auth.ini` avec au minimum :
   - `default_permission = NO_PERMISSIONS` : un nouveau compte n'a accès à rien tant qu'on ne lui a pas donné de droit ;
   - le nom et le mot de passe du compte administrateur, choisi long (au moins 16 caractères).
2. Créer `.env` avec `MLFLOW_FLASK_SERVER_SECRET_KEY`, une clé aléatoire longue, par exemple produite par `python3 -c "import secrets; print(secrets.token_hex(32))"`.

### 2.4 Lancer le service

```bash
docker compose up -d --build
docker compose ps
```

Le service est prêt quand la colonne STATUS indique `(healthy)`, environ 30 à 40 secondes après le lancement.

### 2.5 Créer les comptes

Avec les identifiants administrateur chargés dans l'environnement (saisie masquée, jamais dans la commande) :

```bash
read -r -s -p "Mot de passe admin : " MLFLOW_TRACKING_PASSWORD; echo
export MLFLOW_TRACKING_USERNAME=admin MLFLOW_TRACKING_PASSWORD MLFLOW_TRACKING_URI=http://localhost:5000
python3 scripts/mlflow_comptes.py
```

Le script crée l'expérience `aquabreizh-niveaux-nappes`, les modèles enregistrés `aquabreizh-retenu` et `aquabreizh-secours`, puis les comptes et leurs droits. Il demande le mot de passe de chaque compte, sans l'afficher ni l'enregistrer.

### 2.6 Arrêter, mettre à jour

| Action | Commande |
|---|---|
| Arrêter sans rien perdre | `docker compose stop` |
| Redémarrer | `docker compose up -d` |
| Appliquer une modification du Dockerfile ou du compose | `docker compose up -d --build` |
| Voir les journaux | `docker compose logs --tail 50 mlflow` |

Les essais, modèles et comptes sont dans le volume `mlflow_donnees` : ils survivent à un arrêt, à un redémarrage de la machine et à une reconstruction de l'image.

## 3. Accès, comptes et droits

### 3.1 Se connecter

- Navigateur : ouvrir `http://localhost:5000`. Une fenêtre demande le nom d'utilisateur et le mot de passe.
- Code Python (entraînement) : définir `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` et `MLFLOW_TRACKING_PASSWORD` dans l'environnement, par exemple en chargeant `.env` avec `set -a; source .env; set +a`.

Il n'y a pas de bouton de déconnexion (limite de l'authentification basique) : fermer toutes les fenêtres du navigateur, ou utiliser une fenêtre de navigation privée pour changer de compte.

### 3.2 Comptes et profils

| Compte | Rôle | Droit sur l'expérience et les modèles |
|---|---|---|
| `admin` | gestion des comptes et des droits | administrateur (tous les droits) |
| `jean.depuis` | data scientist | EDIT : lire, créer des essais, enregistrer des modèles |
| `ds.coequipier1`, `ds.coequipier2` | data scientists | EDIT |
| `ci.aquabreizh` | compte de service de l'intégration continue | EDIT |
| `lecteur.brgm` | commanditaire, consultation | READ : lire seulement |

Principe du moindre privilège : chaque compte n'a que les droits de son rôle. Le compte `admin` ne sert qu'à l'administration, pas à l'entraînement courant.

### 3.3 Changer un mot de passe

L'administrateur remplace le mot de passe ; personne ne peut relire un mot de passe existant.

```bash
read -r -s -p "Nouveau mot de passe : " NOUVEAU_MDP; echo
export NOUVEAU_MDP
python3 -c 'import json, os; print(json.dumps({"username": "jean.depuis", "password": os.environ["NOUVEAU_MDP"]}))' \
  | curl -s -o /dev/null -w "%{http_code}\n" -u "$MLFLOW_TRACKING_USERNAME:$MLFLOW_TRACKING_PASSWORD" \
    -X PATCH -H "Content-Type: application/json" -d @- http://localhost:5000/api/2.0/mlflow/users/update-password
```

Résultat attendu : `200`. Vérifier la longueur du mot de passe avant l'envoi (`echo ${#NOUVEAU_MDP}`) : le serveur accepte un mot de passe vide. Python fabrique la requête pour que les caractères spéciaux (guillemets, barres obliques) ne la cassent pas.

## 4. Tests de bon fonctionnement

Tests passés le 14 décembre 2026. Les commandes utilisent les variables d'environnement : aucun mot de passe n'apparaît à l'écran.

### 4.1 Le service et sa configuration

| Test | Commande | Attendu | Obtenu |
|---|---|---|---|
| Service sain | `docker compose ps` | `(healthy)`, port `127.0.0.1:5000` | conforme |
| Version dans le conteneur | `docker compose exec mlflow mlflow --version` | `mlflow, version 3.10.1` | conforme |
| Télémétrie coupée | `docker compose exec mlflow printenv MLFLOW_DISABLE_TELEMETRY` | `true` | conforme |
| Version figée dans le code | `grep -n "3.10.1\|TELEMETRY" docker/Dockerfile.mlflow docker-compose.yml` | 3 lignes | conforme |

### 4.2 L'authentification et les droits

| Compte | Action | Code attendu | Code obtenu |
|---|---|---|---|
| aucun | lire `/health` (public) | 200 | 200 |
| aucun | lire `/version` | 401 | 401 |
| `admin` | lire `/version` | 200 | 200 |
| `lecteur.brgm` (READ) | lire l'expérience | 200 | 200 |
| `lecteur.brgm` (READ) | ajouter une étiquette à l'expérience | 403 | 403 |
| `jean.depuis` (EDIT) | ajouter une étiquette à l'expérience | 200 | 200 |

401 signifie « identité inconnue » ; 403 signifie « identité reconnue, mais droit insuffisant ».

### 4.3 Le connecteur avec la chaîne d'entraînement

| Test | Commande | Attendu | Obtenu le 14/12/2026 |
|---|---|---|---|
| Entraînement tracé | `python3 src/models/pipeline.py 2>&1 \| tee logs/entrainement.log` | deux essais, deux modèles validés | essais `retenu` et `secours`, versions 5 au registre, alias « candidat » |
| Découpage sans fuite | `python3 scripts/verifier_decoupage.py` | toutes les lignes `[OK]`, code 0 | à joindre |

## 5. Dépendances et interconnexions

### 5.1 Dépendances du service

| Dépendance | Version | Rôle |
|---|---|---|
| Image MLflow | `ghcr.io/mlflow/mlflow:v3.10.1` | le serveur |
| `mlflow[auth]` | 3.10.1 | comptes, mots de passe, droits |
| `prometheus-flask-exporter` | 0.23.2 | page `/metrics` |
| Docker Compose | testé en v5.7.2 | lancement et contrôle de santé |

Les versions sont figées dans `docker/Dockerfile.mlflow` : une mise à jour est une décision, notée dans `docs/decisions.md` et testée avant d'être appliquée.

### 5.2 Qui parle au service

| Brique | Sens | Ce qui est échangé | Compte |
|---|---|---|---|
| Chaîne d'entraînement `src/models/pipeline.py` | vers MLflow | paramètres, métriques `val_…` et `test_…`, étiquettes (`commit_git`, `empreinte_donnees`…), artefacts, inscription au registre | `jean.depuis` ou `ci.aquabreizh` |
| Intégration continue (GitHub Actions) | vers MLflow | même chose, lors des entraînements automatiques | `ci.aquabreizh` |
| Navigateur | lecture | consultation des essais, comparaison, registre | selon la personne |
| Contrôle de santé Docker | lecture | `GET /health` toutes les 30 secondes | aucun (page publique) |
| `scripts/surveiller_mlflow.py` | lecture | `/health`, `/version`, `/metrics`, `docker stats` | `admin` |
| API de prévision (compétence C9) | lecture, prévue | chargement du modèle désigné par l'alias | compte en lecture |

### 5.3 Schéma des échanges

```text
  pipeline.py ──(paramètres, métriques, artefacts, registre)──►  MLflow :5000  ◄── navigateur (comptes)
  GitHub Actions (ci.aquabreizh) ─────────────────────────────►      │
  Docker (contrôle de santé) ──── GET /health ────────────────►      │
  surveiller_mlflow.py ────── /version, /metrics ─────────────►      │
                                                                     ▼
                                              volume mlflow_donnees : mlflow.db + artefacts/
```

## 6. Données stockées

| Donnée | Où | Contenu |
|---|---|---|
| Base de suivi | `mlflow.db` (SQLite) | expériences, essais, paramètres, métriques, étiquettes, registre |
| Base des comptes | base d'authentification de MLflow | noms de comptes, mots de passe **hachés** (jamais en clair), droits |
| Artefacts | `/mlflow/artefacts/<expérience>/<essai>/` | `rapport.md`, `evaluation.json`, `modele/` (un modèle XGBoost par horizon et `metadata.json`), `explicabilite/importance_shap.json` et `.png` |

- Données personnelles : uniquement les noms de comptes. Aucune donnée personnelle dans les essais : les données d'entrée sont des mesures publiques de niveaux de nappes, de météo et d'humidité du sol.
- Traçabilité : chaque essai porte le commit Git du code (`commit_git`) et l'empreinte du fichier de données (`empreinte_donnees`).
- Sauvegarde : copier le volume `mlflow_donnees` service arrêté. Vérifier son nom exact avec `docker volume ls` : Docker Compose peut le préfixer du nom du projet.

## 7. Monitorage

### 7.1 Les outils

| Outil | Commande | Ce qu'il surveille |
|---|---|---|
| Contrôle de santé Docker | `docker compose ps` | `/health` toutes les 30 s ; `unhealthy` après 3 échecs |
| Journaux | `docker compose logs --tail 50 mlflow` | démarrage, requêtes, erreurs ; limités à 3 fichiers de 10 Mo |
| Consommation | `docker stats --no-stream aquabreizh-mlflow` | processeur, mémoire |
| Métriques Prometheus | `curl -u … http://localhost:5000/metrics` | nombre de requêtes par code, durées (réservé à admin) |
| Bilan automatique | `python3 scripts/surveiller_mlflow.py` | tout ce qui précède, avec des seuils |

### 7.2 Les métriques Prometheus

Prometheus est le format standard du monitorage de services : une page web donne des compteurs en texte simple, qu'un outil de supervision (Prometheus, Grafana) vient lire à intervalles réguliers.

| Élément | Valeur |
|---|---|
| Activation | option `--expose-prometheus /tmp/mlflow-metriques` dans la commande de lancement (`docker/Dockerfile.mlflow`) |
| Bibliothèque nécessaire | `prometheus-flask-exporter==0.23.2`, installée dans l'image ; sans elle, le serveur ne démarre pas avec cette option |
| Adresse | `http://localhost:5000/metrics` |
| Accès | protégé par l'authentification (401 sans identifiants) ; lu avec le compte `admin` |

Les deux compteurs utilisés :

| Métrique | Ce qu'elle compte |
|---|---|
| `mlflow_http_request_total{method, status}` | le nombre de requêtes reçues depuis le démarrage, par méthode (GET, POST…) et par code de réponse (200, 401, 403, 5xx…) |
| `mlflow_http_request_duration_seconds` | la durée des requêtes, d'où l'on tire le temps de réponse moyen |

Lire les compteurs :

```bash
curl -s -u "$MLFLOW_TRACKING_USERNAME:$MLFLOW_TRACKING_PASSWORD" http://localhost:5000/metrics | grep "^mlflow_http_request_total"
```

Exemple de lecture, le 14 décembre 2026 : `POST 200` = 369 (envois de l'entraînement), `POST 403` = 1 (le lecteur bloqué lors du test de droits), `GET 401` = 3 et `POST 401` = 4 (accès sans identifiants ou avec un mauvais mot de passe). Le monitorage voit donc l'activité normale et les accès refusés.

Aucun serveur Prometheus n'est déployé dans le projet : `scripts/surveiller_mlflow.py` lit cette page et applique les seuils ci-dessous. La page est prête pour un outil de supervision si le service passe en production.

### 7.3 Seuils d'alerte de `surveiller_mlflow.py`

| Indicateur | Seuil | En cas de dépassement |
|---|---|---|
| `/health` | doit répondre « OK » | ALERTE, code de sortie 1 |
| Erreurs serveur (5xx) | au plus 5 % des requêtes | ALERTE, code de sortie 1 |
| Temps de réponse moyen | au plus 1 seconde | ALERTE, code de sortie 1 |

Le code de sortie (0 si sain, 1 si alerte) permet de lancer le script par une tâche planifiée ou une intégration continue, qui préviendra l'équipe.

### 7.4 Mesures du 14 décembre 2026

| Indicateur | Valeur |
|---|---|
| Santé | OK |
| Requêtes depuis le démarrage | 586 |
| Accès refusés (401, 403) | 8 (tests de droits et mot de passe mal saisi) |
| Erreurs serveur (5xx) | 0 |
| Temps de réponse moyen | 0,845 s |
| Mémoire du conteneur | 1 007 Mio sur 3,77 Gio (26 %) |
| Conclusion | service en bonne santé, code 0 |

Analyse : la mémoire du conteneur (1 007 Mio) est élevée pour une machine de 3,8 Go. MLflow lance par défaut 4 processus de travail (*workers*) : valeur vérifiée dans l'aide de la version installée (`docker compose exec mlflow mlflow server --help`, « default: 4 »), et confirmée par `docker top aquabreizh-mlflow` : le serveur lance `uvicorn --workers 4`, qui a 4 processus enfants. Le conteneur fait aussi tourner 5 processus `huey_consumer` (tâches de fond de MLflow), qui consomment eux aussi de la mémoire. Le temps de réponse moyen (0,845 s) inclut l'envoi des fichiers du modèle pendant l'entraînement et une période de saturation de la mémoire : il n'est pas attribué aux seuls *workers*.

Hypothèse et action prévue : réduire à 2 processus (`--workers 2`), suffisants pour une équipe de trois personnes, tout en gardant un processus libre pendant l'envoi d'un fichier. Décision notée dans `docs/decisions.md`, validée en comparant mémoire et temps de réponse avant et après le changement.

## 8. Limites connues et évolutions prévues

| Limite | Conséquence | Évolution prévue |
|---|---|---|
| Authentification basique, sans HTTPS | acceptable seulement parce que le service n'écoute que sur la machine (`127.0.0.1`) | HTTPS par un proxy inverse en cas d'ouverture au réseau |
| Pas de bouton de déconnexion | changer de compte demande de fermer le navigateur | inhérent à l'authentification basique |
| SQLite | un seul serveur, écritures simultanées limitées | PostgreSQL si l'équipe grandit |
| Colonne « Created by » vide dans le registre | l'auteur d'une version se lit dans l'essai source (étiquettes `commit_git`) | aucune |
| Pages « Overview » et « Traces » vides | normal : elles servent aux applications d'IA générative | aucune |
| 4 processus de travail par défaut (vérifié : « default: 4 ») | environ 1 Go de mémoire pour le conteneur | passage à 2 processus, puis nouvelle mesure |