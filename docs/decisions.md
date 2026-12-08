# Décisions – AquaBreizh

Décisions prises après l'EDA (`notebooks/01_eda_aquabreizh.ipynb`).

## 2026-12-03 — Décisions issues de l'EDA

### 1. Stations retenues : 56 sur 57

- **Constat (EDA, partie 2.3) :** 2 stations ont moins de 80 % de jours mesurés.
- **Décision :**
  - j'exclus **03514X0081/PZ** : elle est arrêtée depuis le 30/06/2012 (complétude 44 %) et n'a aucune donnée en validation ni en test ;
  - je garde **03514X0106/F** (77,7 %) : sa validation et son test sont complets, et ses manques, dont un trou de 553 jours, sont limités à l'entraînement.
- **Pourquoi :** une station sans donnée en validation ni en test ne peut pas être évaluée, et elle ne servirait pas dans l'application. Des trous dans l'entraînement réduisent seulement le nombre d'exemples. Ils ne sont pas comblés, pour ne pas inventer de valeurs.
- **Où :** `STATIONS_EXCLUES` dans `build_features.py`.

### 2. Découpage dans le temps : la validation doit contenir une année sèche

- **Constat (EDA, partie 3.4) :** les années aux fins d'été les plus basses (les 20 % les plus basses) sont 2002, 2003, 2005, 2017, 2022 et 2026. Avec le découpage d'origine, la validation (2023-2024) n'en contenait aucune.
- **Décision :** entraînement jusqu'au **31/12/2021**, validation **2022-2024**, test **2025-2026**.
- **Pourquoi :** ma règle de réussite demande de battre la persistance dans 2 régimes sur 3, dont le régime « très bas ». Sans année sèche en validation, ce régime aurait compté trop peu de jours pour conclure. Avec ce découpage, la validation contient la sécheresse de 2022 et le test celle de 2026. L'entraînement garde 4 années sèches.
- **Coût :** une année de moins pour l'entraînement (2022).

### 3. Fenêtres météo : 7, 30, 60 et 90 jours

- **Constat (EDA, partie 4.2 et cellule par classe) :** le lien entre bilan hydrique et variation du niveau est positif dans toutes les stations. Les nappes réactives perdent vite ce lien sur les longs cumuls (0,21 à 90 jours), les inertielles le gardent (0,46 à 90 jours).
- **Décision :** je garde les quatre fenêtres.
- **Pourquoi :** les fenêtres courtes servent aux nappes réactives, les longues aux nappes inertielles. XGBoost choisit celles qui sont utiles, et l'ablation (socle contre socle + météo) mesure l'apport réel de la météo.

### 4. Évaluation par classe de nappe

- **Constat (EDA, partie 5) :** 29 stations inertielles et 28 réactives. Le seuil est la médiane de l'autocorrélation à 30 jours.
- **Décision :** je présente les résultats séparément pour chaque classe.
- **Pourquoi :** les deux classes réagissent différemment à la pluie. Un score moyen cacherait une réussite sur une classe et un échec sur l'autre. Le seuil médian est une convention : il donne deux groupes équilibrés.

### 5. Artificialisation : testée, pas imposée

- **Constat (EDA, partie 6.2) :** taux de 0 % à 77,7 %, médiane 4,4 %. Lien faible avec la réactivité (Spearman −0,30 avec l'amplitude, −0,29 avec l'autocorrélation).
- **Décision :** j'utilise le millésime CORINE 2018, le dernier publié avant le début de la validation, et je teste la variable par ablation (groupe « statique »).
- **Pourquoi :** aucune prévision évaluée n'utilise ainsi une carte publiée après elle. Le lien observé est modeste et peut venir de la géographie : j'attends un gain faible.

### 6. Ce que j'attends de la météo pour prévoir

- **Constat (EDA, cellule par classe) :** le lien entre le bilan **passé** de 7 jours et la variation **future** est de 0,34 à 0,40 pour les nappes inertielles, et proche de 0 pour les réactives.
- **Attente :** un gain du groupe « météo » surtout pour les nappes inertielles. Les nappes réactives dépendent de la pluie à venir, inconnue le jour de la prévision.

## Règle de réussite (fixée avant les essais)

- Horizons évalués : **J+7, J+14 et J+30**.
- Battre la persistance d'au moins **10 %** dans au moins **2 régimes sur 3** (normal, bas, très bas).
- Fourchette 5 %-95 % qui contient **entre 80 % et 100 %** des valeurs réelles.
- Si aucune configuration ne passe la règle, je garde la persistance et je l'écris.

## 2026-12-07 — — Décisions issues du benchmark et choix du modèle

Source : `notebooks/02_benchmark.ipynb`, parties 10 et 11. Données arrêtées au 03/09/2026, 56 stations.

### 7. Modèles comparés

- Références : persistance et normale mensuelle (calculée sur l'entraînement).
- XGBoost en régression quantile (5 %, 50 %, 95 %), 5 configurations d'ablation cumulatives :
  socle, + météo, + humidité du sol, + statique, + identifiant de la station.
- Prophet, un modèle par station, ancré sur le niveau du jour.
- Chronos-2 non évalué : explicabilité faible.
- Tous les modèles sont évalués sur les mêmes lignes (8 190 à J+7, 8 132 à J+14, 8 023 à J+30,
  dont 765 en régime très bas à J+30).

### 8. Résultats sur la validation

| Modèle | Erreur J+7 | Erreur J+14 | Erreur J+30 | Gain sur la persistance | Couverture |
|---|---|---|---|---|---|
| Persistance | 0,235 m | 0,393 m | 0,643 m | – | – |
| Normale mensuelle | 0,621 m | 0,622 m | 0,622 m | −165 % à +3 % | – |
| XGBoost socle | 0,188 m | 0,317 m | 0,480 m | 19 à 25 % | 0,90 à 0,91 |
| XGBoost + statique + station | 0,177 m | 0,295 m | 0,443 m | 25 à 31 % | 0,89 à 0,91 |
| Prophet | 0,210 m | 0,333 m | 0,473 m | 11 à 27 % | 0,98 à 0,996 |

- Toutes les configurations XGBoost passent la règle aux trois horizons (gain de 19 à 31 %,
  3 régimes sur 3, couverture de 0,89 à 0,92).
- Prophet passe aussi (2 régimes sur 3 à J+7, son gain en régime normal étant de 7,8 % à J+7), mais il est moins précis que toutes les configurations XGBoost à J+7 et J+14. Sa fourchette est trop prudente (couverture de 0,98 à 0,996).
- Pour XGBoost, les gains sont les plus forts en régimes bas et très bas (jusqu'à 55 % à J+30).

### 9. Ablation

| Groupe ajouté | Apport, en points de gain |
|---|---|
| Météo | +0,4 à +1,3 |
| Humidité du sol | +0,2 à +0,7 |
| Statique (BDLISA, artificialisation) | +0,8 à +1,2 |
| Identifiant de la station | +2,5 à +3,9 |

- L'hypothèse de l'EDA (décision 6) n'est pas confirmée : la météo n'améliore pas l'erreur des
  nappes inertielles.
- `etp_7j` est la variable la plus utilisée, mais elle est remplaçable par la saison (sin, cos) :
  l'importance ne prouve pas l'apport, l'ablation si.
- Limite : l'ablation est cumulative ; la combinaison « socle + statique + station », sans météo,
  n'a pas été évaluée.

### 10. Choix du modèle

- **Retenu : XGBoost + statique + station.**
- **Justification :** XGBoost est meilleur dans tous
  les régimes, toutes les saisons et toutes les classes de nappe, à tous les horizons, avec une
  couverture correcte. C'est le cas dans les 21 cas évalués (3 horizons × 7 découpages), avec une erreur réduite de 6 à 8 % par rapport à XGBoost socle.
- **Contreparties :** 4 sources nécessaires (Hub'Eau, Open-Meteo, BDLISA, CORINE) ; une nouvelle
  station demande un réentraînement (la variable `code_bss` ne connaît que les 56 stations).
- **Secours :** XGBoost socle (Hub'Eau seulement), si une source manque en production.
- Ce choix est commité avant l'ouverture du test.

### 11. Test final (2025-2026, ouvert une seule fois)


- Date d'ouverture : À COMPLÉTER
- XGBoost + statique + station : gain de … à … %, couverture de … à … ; règle tenue à … horizons sur 3.
- XGBoost socle (secours) : gain de … à … %, couverture de … à … .
- Commentaire (en particulier sur la sécheresse de 2026) : …

## 11. Test final (2025-2026, ouvert une seule fois)

- Date d'effectuation : 07/12/2026, après le commit de la décision.
- XGBoost + statique + station : gain de 31 à 47 % sur la persistance (31,1 % à J+7, 35,5 % à J+14, 47,2 % à J+30), couverture de 0,90 à 0,91 ; règle tenue aux 3 horizons sur 3 (3 régimes sur 3 partout).
- XGBoost socle (secours) : gain de 28 à 37 % (27,7 % à J+7, 30,8 % à J+14, 36,9 % à J+30),
  couverture de 0,91 ; règle tenue aux 3 horizons.
- Commentaire :
    - la fourchette reste bien calibrée sur des données jamais vues (couverture de 0,90 à 0,91) ;
  - limite : les données s'arrêtent le 03/09/2026, donc les dernières prévisions évaluées à J+30
    partent début août. Le test couvre la montée de la sécheresse de 2026, mais pas son creux complet de septembre-octobre.