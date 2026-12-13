"""Script brut (approche TP4) : un entraînement YOLO tracé dans MLflow, sans ZenML.

Exemple : python -m src.train_cv --epochs 3 --imgsz 320
"""
import argparse
import os

import mlflow

from src.yolo_core import DATA_YAML, train_and_log


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO tiny with MLflow tracking.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--lr0", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimizer", default="SGD")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--data", default=DATA_YAML)
    p.add_argument("--exp-name", default="cv_yolo_tiny")
    return p.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(args.exp_name)
    run_name = f"script_e{args.epochs}_sz{args.imgsz}"
    with mlflow.start_run(run_name=run_name):
        out = train_and_log(epochs=args.epochs, imgsz=args.imgsz, lr0=args.lr0, seed=args.seed,
                            model_name=args.model, optimizer=args.optimizer, data=args.data,
                            run_name=run_name)
    print("Métriques :", out["metrics"])


if __name__ == "__main__":
    main()
