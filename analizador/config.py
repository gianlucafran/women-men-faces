# -*- coding: utf-8 -*-
import importlib
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PAQUETES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
    "cv2": "opencv-python",
    "open_clip": "open-clip-torch",
    "PIL": "pillow",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "optuna": "optuna",
    "yaml": "pyyaml",
    "matplotlib": "matplotlib",
}

SEED = 42
REPO_URL = "https://github.com/gianlucafran/women-men-faces.git"
BASE = Path("/content") if Path("/content").is_dir() else Path.cwd()
REPO = BASE / "women-men-faces"
ART = BASE / "runs_analizador"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"

CFG = {
    "N_SPLITS": 5,
    "N_TRIALS": 8,
    "TUNE_EPOCHS": 4,
    "FINAL_EPOCHS": 12,
    "PATIENCE": 3,
    "MIN_DELTA": 1e-4,
    "ARCH_CHOICES": ["resnet18", "efficientnet_b0", "convnext_tiny"],
    "BATCH_CHOICES": [16, 32],
    "WORKERS": 2,
    "MAX_POR_CLASE_GENERO": 500,
    "ETNIA_DIR": None,
    "LATINOS_BOOST": 1.6,
    "LATINOS_MIN_PRECISION": 0.50,
    "NECKLACE_MULT": 2.5,
    "NECKLACE_MIN_PRECISION": 0.15,
    "UMBRAL_BARBA": 0.50,
    "UMBRAL_ACCESORIO": 0.25,
    "UMBRAL_TATUAJE": 0.35,
    "TATTOO_TRIALS": 6,
    "TATTOO_TUNE_EPOCHS": 8,
    "TATTOO_FINAL_EPOCHS": 40,
    "TATTOO_PATIENCE": 10,
}


def asegurar_dependencias():
    faltan = []
    for modulo, paquete in PAQUETES.items():
        try:
            importlib.import_module(modulo)
        except ImportError:
            faltan.append(paquete)
    if faltan:
        print("Instalando dependencias faltantes:", faltan)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *faltan])


def set_seed(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def clonar_repo() -> Path:
    if not REPO.is_dir():
        print("Clonando dataset desde GitHub...")
        subprocess.check_call(["git", "clone", "-q", REPO_URL, str(REPO)])
    return REPO


def enlazar(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)