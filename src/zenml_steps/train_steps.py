from pathlib import Path
from typing import Annotated, Dict, Tuple

import mlflow
from zenml import get_step_context, log_metadata, step
from zenml.client import Client
from zenml.integrations.mlflow.flavors.mlflow_experiment_tracker_flavor import (
    MLFlowExperimentTrackerSettings,
)

from src.yolo_core import train_and_log

# Experiment tracker MLflow de la stack active (mlflow_stack -> mlflow_tracker)
_tracker = Client().active_stack.experiment_tracker
MLFLOW_EXPERIMENT = "cv_yolo_tiny_zenml"


@step(
    experiment_tracker=_tracker.name if _tracker else None,
    settings={"experiment_tracker": MLFlowExperimentTrackerSettings(
        experiment_name=MLFLOW_EXPERIMENT, tags={"source": "zenml"})},
)
def train_yolo_tiny(
    dataset_info: Dict,
    epochs: int = 3,
    imgsz: int = 320,
    lr0: float = 0.005,
    seed: int = 42,
) -> Tuple[Annotated[Path, "yolo_weights"], Annotated[Dict, "val_metrics"], Annotated[str, "mlflow_run_id"]]:
    """Entraîne YOLO tiny.

    ZenML ouvre automatiquement un run MLflow (experiment tracker de la stack) :
    paramètres, métriques et plots y sont loggés. Les poids best.pt sont aussi
    retournés comme artefact ZenML (stocké dans MinIO, bucket zenml-artifacts).
    """
    run_name = get_step_context().pipeline_run.name
    mlflow.set_tag("dataset_dvc_md5", dataset_info["dvc_md5"])
    out = train_and_log(epochs=epochs, imgsz=imgsz, lr0=lr0, seed=seed, run_name=run_name)
    run_id = mlflow.active_run().info.run_id
    log_metadata(metadata={"val_metrics": out["metrics"], "mlflow_run_id": run_id})
    print(f"[train_yolo_tiny] val : {out['metrics']}")
    return Path(out["weights"]), out["metrics"], run_id
