#!/usr/bin/env python3
"""Télécharge les jeux d'images des TD (non versionnés) et les place aux bons endroits.

- dataset-imageface.zip -> TD07/imageface/  et TD11/imageface/   (classification de visages)
- dataset-images.zip    -> TD07_bis/images/ et TD10/images/      (sac de mots visuels, CNN)
"""
import io
import os
import urllib.request
import zipfile

RELEASE = "https://github.com/theodubus/UTC-SY32/releases/download/dataset-v1"
DATASETS = {
    "dataset-imageface.zip": ["TD07", "TD11"],
    "dataset-images.zip": ["TD07_bis", "TD10"],
}


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    for name, targets in DATASETS.items():
        print(f"Téléchargement de {name}…")
        with urllib.request.urlopen(f"{RELEASE}/{name}") as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        for td in targets:
            print(f"  extraction vers {td}/")
            archive.extractall(os.path.join(root, td))
    print("Terminé.")


if __name__ == "__main__":
    main()
