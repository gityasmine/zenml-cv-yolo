"""Lance un run baseline du pipeline ZenML (YOLO tiny, paramètres par défaut).

Dans les versions récentes de ZenML, appeler le pipeline lance directement un run
(il ne faut PAS appeler .run()).
"""
from .yolo_training_pipeline import yolo_training_pipeline


def main() -> None:
    yolo_training_pipeline.with_options(
        run_name="baseline_e3_sz320_{date}_{time}"
    )(epochs=3, imgsz=320)


if __name__ == "__main__":
    main()
