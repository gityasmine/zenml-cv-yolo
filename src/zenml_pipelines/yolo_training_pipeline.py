from zenml import pipeline

from src.zenml_steps.data_steps import prepare_tiny_coco_dataset
from src.zenml_steps.eval_steps import evaluate_yolo
from src.zenml_steps.train_steps import train_yolo_tiny


@pipeline
def yolo_training_pipeline(
    epochs: int = 3,
    imgsz: int = 320,
    lr0: float = 0.005,
    seed: int = 42,
):
    """Pipeline ZenML YOLO tiny : data -> train -> eval.

    1) prepare_tiny_coco_dataset : dvc pull + contrôle du dataset  -> dataset_info
    2) train_yolo_tiny           : entraînement, run MLflow         -> poids, métriques val, run_id
    3) evaluate_yolo             : évaluation sur TEST + verdict     -> evaluation_report
    """
    dataset_info = prepare_tiny_coco_dataset()
    weights, val_metrics, run_id = train_yolo_tiny(
        dataset_info=dataset_info, epochs=epochs, imgsz=imgsz, lr0=lr0, seed=seed)
    evaluate_yolo(yolo_weights=weights, val_metrics=val_metrics, mlflow_run_id=run_id, imgsz=imgsz)
