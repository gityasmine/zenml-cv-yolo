# TP5 – Décision de promotion (Pipeline ZenML CV YOLO)

**Yasmine JAOU** · FIA5 · Année universitaire 2026-2027

## 1. Contexte

- Pipeline : `yolo_training_pipeline` (3 steps : `prepare_tiny_coco_dataset` → `train_yolo_tiny` → `evaluate_yolo`)
- Dataset : `tiny_coco` (classe *person*, 40 train / 10 val / 10 test), versionné par DVC (md5 `cb658351…`, remote MinIO `s3://mlops-dvc`)
- Outils : ZenML 0.99 (serveur + stack `mlflow_stack`) + MLflow 2.22 + DVC + MinIO
- Modèle : YOLOv8n pré-entraîné COCO, optimiseur SGD, lr0 = 0.005, batch 8, seed 42
- Métrique principale : **mAP50-95 sur le jeu de test** (jamais vu pendant l'entraînement ni la sélection d'epoch)

## 2. Runs de pipeline testés

Métriques de **validation** (fin d'entraînement) et de **test** (step `evaluate_yolo`) :

| Run | epochs | imgsz | run ZenML | val mAP50 | val mAP50-95 | test mAP50 | **test mAP50-95** | test precision | test recall | durée |
|-----|--------|-------|-----------|-----------|--------------|------------|-------------------|----------------|-------------|-------|
| 1 (baseline) | 3 | 320 | `baseline_e3_sz320_…` | 0.710 | 0.519 | 0.663 | 0.428 | 0.902 | 0.553 | 18 s |
| — | 3 | 320 | `grid_e3_sz320_…` | *(cache)* | *(cache)* | *(cache)* | *(cache)* | — | — | 3 s |
| 2 | 5 | 320 | `grid_e5_sz320_…` | 0.697 | 0.511 | 0.658 | 0.425 | 0.898 | 0.553 | 20 s |
| 3 | 3 | 416 | `grid_e3_sz416_…` | 0.784 | **0.615** | 0.725 | 0.453 | 0.797 | 0.660 | 17 s |
| 4 | 5 | 416 | `grid_e5_sz416_…` | 0.778 | 0.589 | **0.763** | **0.481** | 0.866 | **0.689** | 23 s |

Le run `grid_e3_sz320` a exactement la même configuration que le baseline : ZenML a **réutilisé les artefacts en cache** pour `train_yolo_tiny` et `evaluate_yolo` (3 s au lieu de 18 s). Seul `prepare_tiny_coco_dataset`, marqué `enable_cache=False`, a été rejoué.

## 3. Analyse rapide

- **Meilleur run (critère principal, test mAP50-95)** : run 4, `epochs=5, imgsz=416`, avec **0.481** contre 0.428 pour le baseline (+12 %). Il est aussi le meilleur en mAP50 et en rappel sur le test.
- **Validation et test ne désignent pas le même gagnant.** En validation, le run 3 (3 epochs) est légèrement devant (0.615 contre 0.589). Avec seulement 10 images de validation, cet écart n'est pas significatif. Le test, lui aussi petit, départage en faveur de 5 epochs : c'est donc lui qui décide.
- **La taille d'image reste le facteur principal**, comme au TP4. Le passage de 320 à 416 px gagne environ +0.03 à +0.05 de mAP50-95 en test. Passer de 3 à 5 epochs n'aide qu'à 416 px ; à 320 px, c'est neutre.
- **Compromis précision / rappel** : à 320 px, le modèle est très précis (0.90) mais rate près de la moitié des personnes (rappel 0.55). À 416 px, il retrouve beaucoup plus de personnes (rappel 0.69) pour une précision encore élevée (0.87). Pour de la détection de personnes, les oublis coûtent généralement plus cher que les fausses alertes : le run 4 est le meilleur compromis.
- **Stabilité et reproductibilité** :
  - Seed fixée (42), SGD et `deterministic=True` (défaut Ultralytics).
  - Le premier passage, refait après correction du dossier de sortie, a redonné **exactement** les mêmes métriques.
  - Le script brut (`python -m src.train_cv`, expérience `cv_yolo_tiny_script`) donne lui aussi exactement les mêmes chiffres que le run baseline du pipeline.
  - En revanche, la variance due au **jeu de données** est forte : 10 images en validation, 10 en test. Un seul objet mal détecté fait bouger le rappel de plusieurs points.
- **Observations sur les artefacts** :
  - **MLflow** (`yolo_plots/`) : `results.png`, matrice de confusion, courbes PR et F1, prédictions sur le lot de validation, plus les poids `best.pt`.
  - **Courbes `results.png`** (run 4) : la perte d'entraînement baisse (box 1.42 → 1.29, cls 1.20 → 0.91), mais le mAP50-95 de validation recule légèrement d'epoch en epoch (0.611 → 0.589) et la perte de validation remonte. Le YOLOv8n pré-entraîné sur COCO détecte déjà les personnes : l'affinage sur 40 images ne l'améliore pas en validation et commence à sur-apprendre.
  - **Matrice de confusion** (validation, run 4) : 29 personnes détectées, 2 manquées et 543 détections sur du fond. Ces faux positifs viennent du seuil de confiance très bas (0.001) qu'Ultralytics utilise en validation pour tracer les courbes PR ; avec un seuil d'usage (≈ 0.25), ils disparaissent en grande partie. Il faudra donc choisir le seuil de confiance avec la courbe F1 (`BoxF1_curve.png`) avant tout déploiement.
  - **ZenML (MinIO, `s3://zenml-artifacts`)** : `dataset_info`, `yolo_weights`, `val_metrics`, `mlflow_run_id` et `evaluation_report` de chaque run. Tous sont relisibles avec `artifact.load()`.

## 4. Décision

- **Modèle proposé pour Staging** : run 4, `grid_e5_sz416` (run MLflow `0f3e4bc4…`), avec le tag `staging_candidate=True` posé par le pipeline.
- **Justification** :
  - **Performance** : meilleur mAP50-95, mAP50 et rappel sur le jeu de test. Il passe les seuils du step d'évaluation (test mAP50 ≥ 0.60, précision ≥ 0.65).
  - **Coût** : 23 s d'entraînement sur CPU/MPS (M1), contre 18 s pour le baseline. L'inférence à 416 px coûte environ 1,5 fois le temps à 320 px (≈ 29 ms contre 19,5 ms mesurés au TP4).
  - **Risques** : jeux de validation et de test minuscules (10 images chacun), et un affinage qui n'améliore pas la validation (début de sur-apprentissage). Les chiffres absolus ne sont donc pas fiables, seule la tendance l'est. Le seuil de confiance reste aussi à fixer.
  - **Conclusion** : Staging pour des tests complémentaires, **pas Production**. Avant d'aller plus loin, il faudrait plus d'images d'entraînement et de test, plusieurs seeds, un arrêt sur la meilleure epoch de validation et un seuil choisi avec la courbe F1.
- **Non promus** :
  - les runs à 320 px (rappel trop faible) ;
  - le run 3, au profil proche du run 4 mais moins bon sur le test.

## 5. Rôle du pipeline ZenML (réflexion courte)

- **Intérêt d'avoir structuré le flux en steps + pipeline** :
  - Chaque étape a des **entrées et sorties typées** (dataset → poids, métriques, run_id → rapport) au lieu d'effets de bord.
  - Le graphe (DAG) est visible dans le dashboard.
  - Un step peut échouer et être corrigé sans tout relancer : les steps déjà réussis sont **mis en cache**.
  - Chaque run garde le lien avec **la version des données** (md5 DVC dans `dataset_info` et en tag MLflow) et avec son **run MLflow** (`mlflow_run_id`).
- **Ce que ZenML apporte par rapport au script brut (TP4)** :
  - Traçabilité de bout en bout : quel code, quelle stack, quelles données, quels artefacts.
  - Artefacts versionnés automatiquement dans MinIO.
  - Cache.
  - Configuration de l'infrastructure (tracker MLflow, stockage) **hors du code**, dans la stack. Le même pipeline pourrait tourner sur Kubernetes ou dans le cloud en changeant seulement d'orchestrateur.
  - Le script brut fait le même entraînement (mêmes métriques), mais sans aucun de ces liens.
- **Idées pour une future intégration CI/CD/CT** (GitHub Actions dans mon cas, l'équivalent de GitLab CI) :
  - **CI** : sur chaque push, lint, tests unitaires des fonctions de `yolo_core`, puis un run « smoke » du pipeline (1 epoch).
  - **CT** : un job planifié (`schedule:`) ou déclenché quand `dvc.lock` change (nouvelles données) relance le pipeline complet.
  - **Porte de promotion** : le step `evaluate_yolo` renvoie déjà `staging_candidate`. La CI lit ce rapport et, s'il est positif et meilleur que le modèle en Staging, enregistre la version dans le Model Registry MLflow.
  - **Prérequis** : une stack distante, avec un serveur ZenML et un stockage S3 accessibles depuis les runners.

## 6. Questions de compréhension (section 5 du sujet)

**À quoi servent concrètement `@step` et `@pipeline` ?**

- **`@step`** transforme une fonction Python en étape suivie par ZenML :
  - ses **sorties** (annotées, par ex. `Annotated[Path, "yolo_weights"]`) deviennent des **artefacts versionnés**, sérialisés dans l'artifact store (MinIO) ;
  - ses **entrées et paramètres** sont enregistrés ;
  - son statut (réussi, échoué, en cache) et ses logs remontent au serveur ;
  - elle peut être **mise en cache** (`enable_cache`) et recevoir des réglages de stack, ici `experiment_tracker=...`, qui ouvre automatiquement un run MLflow.
- **`@pipeline`** décrit **l'enchaînement** des steps. Appeler `yolo_training_pipeline(...)` ne lance pas le code directement : ZenML construit d'abord le **graphe (DAG)** à partir des dépendances de données (dataset → poids et métriques → rapport), l'enregistre sur le serveur, puis le fait exécuter par l'**orchestrateur de la stack active** (ici `local_orch`). Changer d'orchestrateur, par exemple pour Kubernetes, ne demande aucune modification du code.

**Quels artefacts produit chaque step ?**

| Step | Artefacts ZenML (MinIO) | Côté MLflow |
|---|---|---|
| `prepare_tiny_coco_dataset` | `dataset_info` : nombre d'images par split et md5 DVC du dataset. Métadonnée `dataset`. | — |
| `train_yolo_tiny` | `yolo_weights` (fichier `best.pt`), `val_metrics` (précision, rappel, mAP50, mAP50-95), `mlflow_run_id` | Run complet : paramètres, métriques finales et par epoch, plots (`results.png`, matrice de confusion, courbes PR/F1, prédictions), poids `best.pt`, tag `dataset_dvc_md5` |
| `evaluate_yolo` | `evaluation_report` : métriques val et test, seuils, verdict `staging_candidate` | Métriques `test_*` et tag `staging_candidate` ajoutés au run de l'entraînement |

Chaque step produit aussi ses **logs**, stockés dans `s3://zenml-artifacts/logs`.

**Qu'est-ce qui est stocké où ?**

- **ZenML Server** (base MySQL) contient les **métadonnées** :
  - les pipelines, leurs versions et les DAG ;
  - les runs et les steps, avec leur statut, leur durée et l'information de cache ;
  - les stacks, leurs composants et les secrets ;
  - les liens vers les artefacts et les métadonnées loggées (`log_metadata`).
- **MinIO, bucket `zenml-artifacts`**, contient le **contenu** des artefacts ZenML (sorties sérialisées de chaque step) et les logs des steps. Ce sont ces fichiers qu'on relit avec `artifact.load()`.
- **MLflow** (SQLite et bucket MinIO `mlflow-artifacts`) contient le **suivi d'expérience** : paramètres, métriques et courbes, artefacts d'entraînement à inspecter (plots, poids), ainsi que l'écran de comparaison entre runs.
- **Le lien entre les deux** : le run MLflow porte le nom du run ZenML, et le run ZenML garde l'identifiant du run MLflow (artefact `mlflow_run_id`).
