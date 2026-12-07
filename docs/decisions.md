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