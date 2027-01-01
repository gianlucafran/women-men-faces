# -*- coding: utf-8 -*-
import json
import shutil
from pathlib import Path

import numpy as np
import optuna
import yaml
from sklearn.model_selection import KFold

from .config import ART, CFG, DEVICE, IMG_EXT, SEED, enlazar
from .datos import preparar_tatuaje


def _kwargs_yolo(hp, data, epocas, batch, paciencia, proyecto, nombre, cierre_mosaic, semilla):
    return dict(
        data=str(data),
        epochs=epocas,
        imgsz=640,
        batch=batch,
        lr0=hp["lr0"],
        weight_decay=hp["weight_decay"],
        device=0 if DEVICE.type == "cuda" else "cpu",
        seed=semilla,
        project=str(proyecto),
        name=nombre,
        patience=paciencia,
        hsv_h=0.015,
        hsv_s=hp["hsv_s"],
        hsv_v=hp["hsv_v"],
        scale=hp["scale"],
        translate=hp["translate"],
        mosaic=hp["mosaic"],
        close_mosaic=cierre_mosaic,
        exist_ok=True,
        verbose=False,
        plots=False,
    )


def _entrenar_yolo(pesos, kwargs):
    from ultralytics import YOLO

    modelo = YOLO(pesos)
    res = modelo.train(**kwargs)
    met = None
    for cand in (
        getattr(res, "results_dict", None),
        res if isinstance(res, dict) else None,
        getattr(modelo.trainer, "metrics", None),
    ):
        if isinstance(cand, dict) and cand:
            met = cand
            break
    return Path(modelo.trainer.best), (met or {})


def entrenar_tatuaje(repo):
    yaml_path, yolo_dir, labels_de = preparar_tatuaje(repo)
    runs = ART / "tattoo_runs"

    def objetivo(trial):
        hp = {
            "weights": trial.suggest_categorical("weights", ["yolo11n.pt", "yolo11s.pt"]),
            "batch": trial.suggest_categorical("batch", [16, 32]),
            "lr0": trial.suggest_float("lr0", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 2e-3, log=True),
            "hsv_s": trial.suggest_float("hsv_s", 0.3, 0.7),
            "hsv_v": trial.suggest_float("hsv_v", 0.25, 0.6),
            "scale": trial.suggest_float("scale", 0.25, 0.6),
            "translate": trial.suggest_float("translate", 0.05, 0.2),
            "mosaic": trial.suggest_float("mosaic", 0.4, 0.9),
        }
        kw = _kwargs_yolo(
            hp,
            yaml_path,
            CFG["TATTOO_TUNE_EPOCHS"],
            hp["batch"],
            max(3, CFG["TATTOO_PATIENCE"] // 2),
            runs / "optuna",
            f"trial_{trial.number:02d}",
            2,
            SEED,
        )
        _, met = _entrenar_yolo(hp["weights"], kw)
        return float(met.get("metrics/mAP50-95(B)", 0.0))

    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    estudio.optimize(objetivo, n_trials=CFG["TATTOO_TRIALS"])
    best = dict(estudio.best_params)
    print(f"Mejores hiperparámetros tatuaje: {best} | mAP50-95 tuning: {estudio.best_value:.4f}")

    imgs = []
    for sp in ("train", "val"):
        imgs += sorted(p for p in (yolo_dir / "images" / sp).glob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    ciclos, mejor = [], None
    for k, (tr, va) in enumerate(kf.split(imgs), 1):
        froot = ART / "tattoo_cv" / f"fold_{k}"
        shutil.rmtree(froot, ignore_errors=True)
        for tag, idxs in (("train", tr), ("val", va)):
            for i in idxs:
                img = imgs[i]
                enlazar(img, froot / "images" / tag / img.name)
                enlazar(labels_de[img.name], froot / "labels" / tag / f"{img.stem}.txt")
        fyaml = froot / "fold.yaml"
        fyaml.write_text(
            yaml.safe_dump(
                {"path": str(froot), "train": "images/train", "val": "images/val", "nc": 1, "names": ["tattoo"]},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        kw = _kwargs_yolo(
            best,
            fyaml,
            CFG["TATTOO_FINAL_EPOCHS"],
            int(best["batch"]),
            CFG["TATTOO_PATIENCE"],
            runs / "cv",
            f"fold_{k}",
            8,
            SEED + k,
        )
        pesos_k, met = _entrenar_yolo(best["weights"], kw)
        m50 = float(met.get("metrics/mAP50(B)", 0.0))
        m95 = float(met.get("metrics/mAP50-95(B)", 0.0))
        ciclos.append((m50, m95))
        print(f"Ciclo {k}/5 | mAP50={m50:.4f} | mAP50-95={m95:.4f}")
        if mejor is None or m95 > mejor["m95"]:
            mejor = {"ciclo": k, "m95": m95, "weights": str(pesos_k)}

    arr = np.array(ciclos)
    print("\n=== Estabilidad CV tatuajes (5 ciclos) ===")
    print(f"mAP50:    {arr[:, 0].mean():.4f} ± {arr[:, 0].std():.4f}")
    print(f"mAP50-95: {arr[:, 1].mean():.4f} ± {arr[:, 1].std():.4f}")

    info = {
        "best_params": best,
        "mejor_ciclo": mejor["ciclo"],
        "weights": mejor["weights"],
        "cv": [{"mAP50": a, "mAP50-95": b} for a, b in ciclos],
    }
    (ART / "tattoo.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mejor ciclo tatuajes: {mejor['ciclo']} -> {mejor['weights']}")
    return info


def cargar_tatuaje():
    ruta = ART / "tattoo.json"
    if not ruta.exists():
        return None
    from ultralytics import YOLO

    info = json.loads(ruta.read_text(encoding="utf-8"))
    return YOLO(info["weights"])