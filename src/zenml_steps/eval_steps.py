import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Dict

from mlflow import MlflowClient
from zenml import log_metadata, step
from zenml.client import Client

from src.yolo_core import evaluate_on_test

# Critères minimaux pour proposer un modèle en Staging (sur le jeu de TEST)
THRESHOLDS = {"test_mAP50": 0.60, "test_precision": 0.65}


@step
def evaluate_yolo(
    yolo_weights: Path,
    val_metrics: Dict,
    mlflow_run_id: str,
    imgsz: int = 320,
) -> Annotated[Dict, "evaluation_report"]:
    """Évalue le modèle sur le split TEST, complète le run MLflow et rend un verdict.

    Le verdict (staging_candidate) est un artefact ZenML : il pourra servir de
    "porte" dans une future chaîne CI/CD/CT.
    """
    # L'artefact ZenML est restitué sans extension (".../file_data") alors
    # qu'Ultralytics déduit le format du suffixe : on le recopie en .pt.
    with tempfile.TemporaryDirectory() as tmp:
        weights_pt = Path(tmp) / "best.pt"
        shutil.copy(yolo_weights, weights_pt)
        test = evaluate_on_test(str(weights_pt), imgsz=imgsz)

    # Les métriques de test rejoignent le run MLflow créé par le step d'entraînement
    tracker = Client().active_stack.experiment_tracker
    client = MlflowClient(tracking_uri=tracker.get_tracking_uri())
    for k, v in test.items():
        client.log_metric(mlflow_run_id, k, v)

    passed = {k: test[k] >= v for k, v in THRESHOLDS.items()}
    report = {"val": val_metrics, "test": test, "thresholds": THRESHOLDS,
              "checks": passed, "staging_candidate": all(passed.values()),
              "mlflow_run_id": mlflow_run_id}
    client.set_tag(mlflow_run_id, "staging_candidate", str(report["staging_candidate"]))
    log_metadata(metadata={"test_metrics": test, "staging_candidate": report["staging_candidate"]})
    print(f"[evaluate_yolo] test : {test} -> staging_candidate={report['staging_candidate']}")
    return report
