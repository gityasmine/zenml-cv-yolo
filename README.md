# TP5 – Pipeline ZenML pour YOLO tiny (DVC + MLflow + MinIO)

**Yasmine JAOU** · FIA5 · MLOps · Année universitaire 2026-2027

Dépôt : https://github.com/gityasmine/zenml-cv-yolo
(importé, avec son historique, du dépôt de départ `gitlab.com/tps_mlops/zenml-cv-yolo`)

## Objectif

Reprendre l'entraînement YOLO du TP4 et l'exécuter sous forme de **pipeline ZenML** (`data → train → eval`). Les runs sont enregistrés dans un **ZenML Server**, les métriques dans **MLflow** et les artefacts dans **MinIO**.

## Livrables

| Livrable | Emplacement |
|---|---|
| Captures ZenML : runs du pipeline | [`docs/captures/zenml_liste_runs.png`](docs/captures/zenml_liste_runs.png), [`zenml_dag_baseline.jpg`](docs/captures/zenml_dag_baseline.jpg), [`zenml_dag_cache.jpg`](docs/captures/zenml_dag_cache.jpg) |
| Capture ZenML : stack | [`docs/captures/zenml_stack.png`](docs/captures/zenml_stack.png) |
| Captures MLflow : liste + comparaison | [`docs/captures/mlflow_liste_runs.jpg`](docs/captures/mlflow_liste_runs.jpg), [`mlflow_comparaison_parallel.png`](docs/captures/mlflow_comparaison_parallel.png), [`mlflow_comparaison_metriques.png`](docs/captures/mlflow_comparaison_metriques.png) |
| Tableau de décision complété | [`reports/templates/decision_template_zenml.md`](reports/templates/decision_template_zenml.md) |
| Sorties texte des commandes | [`docs/captures/01_config_stack.txt`](docs/captures/01_config_stack.txt) … [`04_artefacts_minio.txt`](docs/captures/04_artefacts_minio.txt) |

## Architecture

```text
                       ┌─────────────── ZenML Server (Docker, :8081) ── MySQL
                       │                 runs, DAG, stack, métadonnées
 python -m src.zenml_pipelines.run_…    │
  (orchestrateur local, venv)  ─────────┤
   1. prepare_tiny_coco_dataset ── dvc pull ◄── MinIO s3://mlops-dvc
   2. train_yolo_tiny ──────────── run MLflow ─► MLflow (Docker, :5001) ─► MinIO s3://mlflow-artifacts
   3. evaluate_yolo (split test)   │
                       └── artefacts des steps ─► MinIO s3://zenml-artifacts
```

Stack ZenML `mlflow_stack` :
- orchestrateur `local_orch` (local) ;
- artifact store `minio_artifacts` (S3 / MinIO) ;
- experiment tracker `mlflow_tracker` (MLflow).

## Le pipeline

| Step | Rôle | Artefacts produits (stockés dans MinIO) |
|---|---|---|
| `prepare_tiny_coco_dataset` | `dvc pull`, contrôle du nombre d'images par split, md5 DVC du dataset. `enable_cache=False`, car il dépend d'un état externe. | `dataset_info` |
| `train_yolo_tiny` | Entraînement YOLOv8n. ZenML ouvre automatiquement un run MLflow : paramètres, métriques par epoch, plots, `best.pt`. | `yolo_weights`, `val_metrics`, `mlflow_run_id` |
| `evaluate_yolo` | Évaluation sur le **split test** (jamais utilisé pour entraîner), métriques `test_*` ajoutées au même run MLflow, verdict selon des seuils. | `evaluation_report` (avec `staging_candidate`) |

La logique YOLO est dans [`src/yolo_core.py`](src/yolo_core.py). Elle est partagée par les steps et par le script brut [`src/train_cv.py`](src/train_cv.py) (approche du TP4).

## Procédure d'exécution

### 1. Infrastructure

```bash
# Ports hôte (macOS : 5000 = Récepteur AirPlay ; ici 8080 était déjà pris par un autre service)
printf 'MLFLOW_PORT=5001\nZENML_PORT=8081\n' > .env
docker compose up -d --build
```

- MLflow : http://localhost:5001
- ZenML : http://localhost:8081
- Console MinIO : http://localhost:9001

Au premier lancement, le ZenML Server demande d'**activer** le serveur en créant le compte admin. On peut le faire dans le dashboard ou via l'API `PUT /api/v1/activate`.

### 2. Environnement Python

```bash
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 3. Connexion au serveur et création de la stack

```bash
zenml login http://localhost:8081          # ou --api-key avec un compte de service
zenml init
```

Le sujet indique `zenml connect`. Cette commande n'existe plus dans ZenML 0.99 : elle est remplacée par `zenml login`.

La stack n'existait pas sur mon serveur, puisque je l'ai déployé moi-même. Je l'ai donc créée avec les commandes de l'annexe du sujet. Sortie complète : [`docs/captures/01_config_stack.txt`](docs/captures/01_config_stack.txt).

```bash
zenml experiment-tracker register mlflow_tracker --flavor=mlflow \
    --tracking_uri=http://localhost:5001 --tracking_token=dummy-token
zenml secret create minio_zenml_secret --aws_access_key_id=minio --aws_secret_access_key=minio12345
zenml artifact-store register minio_artifacts --flavor=s3 --path=s3://zenml-artifacts \
    --authentication_secret=minio_zenml_secret \
    --client_kwargs='{"endpoint_url": "http://minio.orb.local:9000", "region_name": "us-east-1"}'
zenml orchestrator register local_orch --flavor=local
zenml stack register mlflow_stack -o local_orch -a minio_artifacts -e mlflow_tracker
zenml stack set mlflow_stack
```

> **Endpoint MinIO** : le ZenML Server tourne dans un conteneur. Il remplace donc `localhost` et `127.0.0.1` par `host.docker.internal` dans la configuration de l'artifact store. Or ce nom n'est pas résolu sur le Mac, où s'exécutent les steps, et le premier run échouait avec *« Cannot connect to host host.docker.internal:9000 »*.
>
> J'utilise donc `minio.orb.local`, le nom DNS qu'OrbStack donne au conteneur `minio`. Avec Docker Desktop, on peut à la place ajouter `127.0.0.1 host.docker.internal` dans `/etc/hosts`.

### 4. Données (DVC)

```bash
dvc repro                                    # construit data/tiny_coco (étape make_tiny_person)
dvc remote add -d storage s3://mlops-dvc
dvc remote modify storage endpointurl http://localhost:9000
dvc remote modify storage use_ssl false
dvc remote modify --local storage access_key_id minio            # identifiants dans .dvc/config.local,
dvc remote modify --local storage secret_access_key minio12345   # non versionné
dvc push
```

Le `dvc.yaml` de départ déclarait `data/coco128` comme dépendance. Ce dossier n'est pas suivi, puisque le script le télécharge lui-même, et `dvc repro` échouait. Il ne dépend donc plus que du script.

### 5. Lancer les pipelines

```bash
bash scripts/run_zenml_pipeline.sh     # baseline : epochs=3, imgsz=320
bash scripts/run_zenml_grid.sh         # grille : epochs {3,5} × imgsz {320,416}
python -m src.train_cv --exp-name cv_yolo_tiny_script   # (comparaison) script brut, sans ZenML
```

## Résultats

### ZenML

![Runs ZenML](docs/captures/zenml_liste_runs.png)

![DAG du baseline](docs/captures/zenml_dag_baseline.jpg)

Le run `grid_e3_sz320` a la même configuration que le baseline. ZenML a donc **réutilisé en cache** les steps d'entraînement et d'évaluation, et le run a pris 3 s au lieu de 18 s :

![DAG avec cache](docs/captures/zenml_dag_cache.jpg)

![Stack](docs/captures/zenml_stack.png)

### MLflow (expérience `cv_yolo_tiny_zenml`)

Chaque run MLflow porte le nom du run ZenML qui l'a produit, ainsi que le md5 DVC du dataset (tag `dataset_dvc_md5`).

![Runs MLflow](docs/captures/mlflow_liste_runs.jpg)

![Comparaison](docs/captures/mlflow_comparaison_parallel.png)

![Métriques comparées](docs/captures/mlflow_comparaison_metriques.png)

| Run | epochs | imgsz | val mAP50-95 | test mAP50 | **test mAP50-95** | test rappel |
|---|---|---|---|---|---|---|
| baseline | 3 | 320 | 0.519 | 0.663 | 0.428 | 0.553 |
| grid | 5 | 320 | 0.511 | 0.658 | 0.425 | 0.553 |
| grid | 3 | 416 | **0.615** | 0.725 | 0.453 | 0.660 |
| grid | 5 | 416 | 0.589 | **0.763** | **0.481** | **0.689** |

**Décision : `grid_e5_sz416` proposé pour Staging.** Il obtient le meilleur score sur le jeu de test, sur toutes les métriques sauf la précision. Il n'est pas proposé en Production, car les jeux de validation et de test sont minuscules. L'analyse complète, dont la réflexion sur l'apport de ZenML, est dans le [tableau de décision](reports/templates/decision_template_zenml.md).

**Reproductibilité** : le script brut et le run baseline du pipeline donnent exactement les mêmes métriques (0.710 / 0.519 en validation). Relancer toute la grille redonne aussi des chiffres identiques.

## Corrections apportées au dépôt de départ

| Problème | Correction |
|---|---|
| Les steps n'échangeaient aucune donnée : l'entraînement était lancé en sous-processus, le step d'évaluation ne faisait qu'un `print`, et une erreur d'entraînement ne faisait pas échouer le pipeline. | Steps avec **artefacts typés** (dataset → poids, métriques, run_id → rapport), une évaluation réelle sur le split test, et des exceptions qui remontent. |
| Le run MLflow n'était pas relié au pipeline, et le nom d'expérience était codé en dur. | Run ouvert par l'**experiment tracker de la stack** (`experiment_tracker=` sur le step) et nommé comme le run ZenML. |
| `optimizer=auto`, mauvais dossier de résultats, callback MLflow d'Ultralytics (bugs du TP4) | Repris dans `src/yolo_core.py` (SGD, `trainer.save_dir`, callback désactivé). |
| `configs/tiny_coco.yaml` utilisait `test: images/val` | Utilisation de `data/tiny_coco.yaml`, avec de vrais splits train / val / test. |
| Ultralytics écrivait ses résultats dans le dossier `runs/` du TP4 : son réglage global `runs_dir` est partagé entre projets. | Dossier de sortie absolu propre au projet (`RUNS_DIR`). |
| L'artefact `best.pt` revient de ZenML sans extension (`file_data`), et Ultralytics le refuse. | Copie temporaire en `.pt` avant l'évaluation. |
| `zenml connect` supprimé, images `latest` (serveur ≠ client), `minio/minio` retirée de Docker Hub, artefacts MLflow hors de MinIO | `zenml login`, serveur fixé en **0.99.0** (même version que le client), `pgsty/minio`, MLflow 2.22.4 + boto3 avec artefacts dans MinIO, healthchecks et ports configurables. |
| Télémétrie ZenML active par défaut | Désactivée côté serveur (`ZENML_ANALYTICS_OPT_IN=false`) et côté client. |
