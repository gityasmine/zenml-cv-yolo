"""Grille de runs du pipeline ZenML : epochs x imgsz (4 runs)."""
from .yolo_training_pipeline import yolo_training_pipeline

CONFIGS = [
    {"epochs": 3, "imgsz": 320},
    {"epochs": 5, "imgsz": 320},
    {"epochs": 3, "imgsz": 416},
    {"epochs": 5, "imgsz": 416},
]


def main() -> None:
    for cfg in CONFIGS:
        print(f"[ZenML] Lancement du pipeline avec : {cfg}")
        yolo_training_pipeline.with_options(
            run_name=f"grid_e{cfg['epochs']}_sz{cfg['imgsz']}" + "_{date}_{time}"
        )(**cfg)


if __name__ == "__main__":
    main()
