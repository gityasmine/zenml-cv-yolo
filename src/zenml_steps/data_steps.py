import json
import subprocess
from pathlib import Path
from typing import Annotated, Dict

import yaml
from zenml import log_metadata, step

DATA_DIR = Path("data/tiny_coco")


@step(enable_cache=False)  # dépend du remote DVC (état externe) : toujours rejoué
def prepare_tiny_coco_dataset() -> Annotated[Dict, "dataset_info"]:
    """Récupère le dataset versionné (dvc pull) et vérifie son contenu.

    Retourne un résumé (nombre d'images par split, hash DVC du dataset) qui devient
    un artefact ZenML : chaque run de pipeline sait sur QUELLE version des données
    il a été entraîné.
    """
    print("[prepare_tiny_coco_dataset] dvc pull ...")
    subprocess.run(["dvc", "pull", "-q"], check=True)

    counts = {split: len(list((DATA_DIR / "images" / split).glob("*.jpg")))
              for split in ("train", "val", "test")}
    if min(counts.values()) == 0:
        raise RuntimeError(f"Dataset incomplet : {counts}")

    lock = yaml.safe_load(Path("dvc.lock").read_text())
    dvc_md5 = lock["stages"]["make_tiny_person"]["outs"][0]["md5"]
    info = {"path": str(DATA_DIR), "images": counts, "dvc_md5": dvc_md5}
    log_metadata(metadata={"dataset": info})
    print("[prepare_tiny_coco_dataset]", json.dumps(info))
    return info
