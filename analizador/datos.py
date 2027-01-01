# -*- coding: utf-8 -*-
import csv
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import ART, CFG, IMG_EXT, SEED, enlazar
from .etiquetas import (
    ACC_CLASES,
    DEDOS_NAMES,
    ETH_CLASES,
    GROSOR_NAMES,
    MAP_DEDOS,
    MAP_GROSOR,
    canon_accesorio,
    canon_etnia,
)


def buscar_carpeta(raiz, pred):
    for root, dirs, _ in os.walk(raiz):
        dirs[:] = [d for d in dirs if not d.startswith((".", "_"))]
        if pred(Path(root), dirs):
            return Path(root)
    return None


class ClaheLab:
    """CLAHE en el canal L (espacio LAB). Realza la textura de la barba."""

    def __init__(self, clip=2.0, grid=(8, 8)):
        self.clip = clip
        self.grid = grid

    def __call__(self, img):
        lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=self.clip, tileGridSize=self.grid).apply(l)
        return Image.fromarray(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB))


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])
VELLO_EVAL_TF = transforms.Compose([ClaheLab(), transforms.Resize((224, 224)), transforms.ToTensor(), NORM])

TF_GENERO = (
    transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), NORM]),
    EVAL_TF,
)
TF_ETNIA = (
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        NORM,
    ]),
    EVAL_TF,
)
TF_MANOS = (
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        NORM,
    ]),
    EVAL_TF,
)
TF_VELLO = (
    transforms.Compose([
        ClaheLab(),
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        NORM,
    ]),
    VELLO_EVAL_TF,
)
TF_ACCESORIOS = (
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        NORM,
    ]),
    EVAL_TF,
)
TF_INFER = {
    "genero": EVAL_TF,
    "etnia": EVAL_TF,
    "manos": EVAL_TF,
    "vello": VELLO_EVAL_TF,
    "accesorios": EVAL_TF,
}


class DatasetImagenes(Dataset):
    def __init__(self, frame, heads, tf):
        self.rutas = frame["image_path"].tolist()
        self.Y = frame[heads].to_numpy(dtype=np.int64)
        self.tf = tf

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        img = Image.open(self.rutas[i]).convert("RGB")
        return self.tf(img), self.Y[i]


def frame_genero(repo):
    raiz = buscar_carpeta(repo, lambda p, d: {"men", "women"} <= {x.lower() for x in d})
    if raiz is None:
        raise FileNotFoundError(f"No se encontró carpeta con 'men' y 'women' en {repo}")
    rng = random.Random(SEED)
    clases = ["men", "women"]
    filas = []
    for i, c in enumerate(clases):
        carpeta = next(p for p in raiz.iterdir() if p.is_dir() and p.name.lower() == c)
        imgs = sorted(p for p in carpeta.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
        sel = rng.sample(imgs, min(CFG["MAX_POR_CLASE_GENERO"], len(imgs)))
        print(f"  {c}: {len(imgs)} disponibles -> {len(sel)} seleccionadas")
        filas += [{"image_path": str(p), "genero": i, "grupo": None} for p in sel]
    return pd.DataFrame(filas), clases


def frame_etnia(repo):
    if CFG["ETNIA_DIR"]:
        raiz = Path(CFG["ETNIA_DIR"])
    else:
        raiz = buscar_carpeta(
            repo,
            lambda p, d: p.name.lower() in ("dataset_etnia", "dataset_etnias")
            and sum(canon_etnia(x) is not None for x in d) >= 2,
        )
    if raiz is None or not raiz.is_dir():
        raise FileNotFoundError("No se encontró 'dataset_etnia' en el repositorio")
    filas = []
    for carpeta in sorted(raiz.iterdir()):
        c = canon_etnia(carpeta.name) if carpeta.is_dir() else None
        if c is None:
            continue
        imgs = sorted(p for p in carpeta.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
        print(f"  {c}: {len(imgs)} imágenes")
        filas += [{"image_path": str(p), "etnia": ETH_CLASES.index(c), "grupo": None} for p in imgs]
    return pd.DataFrame(filas)


def frame_manos(repo):
    d = repo / "dataset_manos_dimensiones"
    csv_path = d / "HandInfo.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No existe {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
    if "gender" not in df.columns:
        raise FileNotFoundError("HandInfo.csv no tiene la columna 'gender'")

    indice = {p.name.lower(): p for p in (d / "Hands").rglob("*") if p.is_file()}

    def ruta(nombre):
        n = str(nombre).strip()
        cand = n if n.lower().endswith((".jpg", ".jpeg", ".png")) else f"{n}.jpg"
        q = indice.get(cand.lower())
        return str(q) if q else None

    df["image_path"] = df["imageName"].map(ruta)
    df = df[df["image_path"].notna()].copy()
    df["genero_mano"] = df["gender"].str.lower().map({"male": 0, "female": 1}).fillna(-1).astype(int)
    heads = ["genero_mano"]
    nombres = {"genero_mano": ["masculina", "femenina"]}
    if {"dedos", "grosor"} <= set(df.columns):
        df["y_dedos"] = df["dedos"].str.lower().map(MAP_DEDOS).fillna(-1).astype(int)
        df["y_grosor"] = df["grosor"].str.lower().map(MAP_GROSOR).fillna(-1).astype(int)
        heads += ["y_dedos", "y_grosor"]
        nombres.update({"y_dedos": DEDOS_NAMES, "y_grosor": GROSOR_NAMES})
    df = df[(df[heads] >= 0).any(axis=1)].copy()
    df["grupo"] = pd.to_numeric(df["id"].astype(str).str.extract(r"(\d{5})", expand=False), errors="coerce")
    print(f"  manos: {len(df)} filas válidas")
    return df[["image_path", *heads, "grupo"]].reset_index(drop=True), heads, nombres


def frame_vello(repo):
    d = repo / "vellofacial_dataset"
    csv_path = d / "data_facial_hair.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No existe {csv_path}")
    raw = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in raw.columns}
    fcol = cols.get("file") or cols.get("filename") or cols.get("image")
    tcol = cols.get("type") or cols.get("label") or cols.get("class")
    scol = cols.get("split")
    if not (fcol and tcol):
        raise FileNotFoundError(f"Columnas inesperadas en CSV de vello: {list(raw.columns)}")

    indice = {}
    for sp in ("train", "validate", "valid", "test"):
        if (d / sp).is_dir():
            for p in (d / sp).rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXT:
                    indice.setdefault(p.name, []).append(p)

    filas = []
    for _, r in raw.iterrows():
        etiqueta = str(r[tcol]).strip().lower()
        if etiqueta not in ("no_beard", "beard"):
            continue
        hint = str(r[scol]).strip().lower() if scol and pd.notna(r[scol]) else ""
        directa = d / str(r[fcol]).strip()
        if directa.is_file():
            img = directa
        else:
            cands = indice.get(Path(str(r[fcol]).strip()).name, [])
            if not cands:
                continue
            img = next((p for p in cands if p.parent.name.lower() == hint), cands[0])
        es_test = "test" in (img.parent.name.lower(), hint)
        filas.append({
            "image_path": str(img),
            "barba": 1 if etiqueta == "beard" else 0,
            "grupo": None,
            "split": "test" if es_test else "cv",
        })
    df = pd.DataFrame(filas).drop_duplicates("image_path")
    print(f"  vello: CV={int((df.split == 'cv').sum())} | test={int((df.split == 'test').sum())}")
    return df[df.split == "cv"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)


def etiqueta_accesorio(img, lbl, nombres_yaml):
    c = canon_accesorio(img.stem)
    if c:
        return c
    if lbl.is_file():
        lineas = [ln.split() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if lineas:
            try:
                cid = int(float(lineas[0][0]))
                if 0 <= cid < len(nombres_yaml):
                    return canon_accesorio(nombres_yaml[cid])
            except ValueError:
                pass
    return None


def frame_accesorios(repo):
    d = repo / "accesorios_dataset"
    if not d.is_dir():
        raise FileNotFoundError("No se encontró accesorios_dataset")
    nombres_yaml = []
    ypath = d / "data.yaml"
    if ypath.is_file():
        cfg = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
        nm = cfg.get("names", [])
        nombres_yaml = [nm[k] for k in sorted(nm, key=int)] if isinstance(nm, dict) else list(nm)

    filas = []
    for sp in ("train", "valid", "test"):
        img_dir, lbl_dir = d / sp / "images", d / sp / "labels"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.rglob("*")):
            if not (img.is_file() and img.suffix.lower() in IMG_EXT):
                continue
            c = etiqueta_accesorio(img, lbl_dir / f"{img.stem}.txt", nombres_yaml)
            if c:
                filas.append({"image_path": str(img), "clase": c, "split": "test" if sp == "test" else "cv"})
    df = pd.DataFrame(filas)
    if df.empty:
        raise FileNotFoundError("No se pudieron asignar etiquetas a ninguna imagen de accesorios")
    presentes = sorted(df["clase"].unique(), key=ACC_CLASES.index)
    df["accesorio"] = df["clase"].map({c: i for i, c in enumerate(presentes)})
    print("  accesorios:", df["clase"].value_counts().to_dict())
    return (
        df[df.split == "cv"].reset_index(drop=True),
        df[df.split == "test"].reset_index(drop=True),
        presentes,
    )


def parse_csv_tatuajes(csv_path):
    por_archivo = {}
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        rd = csv.DictReader(f)
        fm = {k.lower().strip(): k for k in (rd.fieldnames or [])}

        def col(*alts):
            return next((fm[a] for a in alts if a in fm), None)

        fn = col("filename", "file_name", "image")
        w, h = col("width"), col("height")
        x1, y1 = col("xmin", "x_min", "x1"), col("ymin", "y_min", "y1")
        x2, y2 = col("xmax", "x_max", "x2"), col("ymax", "y_max", "y2")
        if not all([fn, w, h, x1, y1, x2, y2]):
            raise ValueError(f"Columnas inesperadas en {csv_path}: {rd.fieldnames}")

        for row in rd:
            nombre = Path((row.get(fn) or "").strip()).name
            if not nombre:
                continue
            por_archivo.setdefault(nombre, [])
            try:
                W, H = float(row[w]), float(row[h])
                a, b = float(row[x1]), float(row[y1])
                c, d = float(row[x2]), float(row[y2])
            except (TypeError, ValueError):
                continue
            if W <= 0 or H <= 0:
                continue
            a, c = min(max(a, 0.0), W), min(max(c, 0.0), W)
            b, d = min(max(b, 0.0), H), min(max(d, 0.0), H)
            bw, bh = c - a, d - b
            if bw <= 0 or bh <= 0:
                continue
            por_archivo[nombre].append((((a + c) / 2) / W, ((b + d) / 2) / H, bw / W, bh / H))
    return por_archivo


def preparar_tatuaje(repo):
    src = repo / "tatuaje_dataset"
    if not src.is_dir():
        raise FileNotFoundError("No se encontró tatuaje_dataset")
    yolo_dir = ART / "tattoo_yolo"
    shutil.rmtree(yolo_dir, ignore_errors=True)
    labels_de = {}
    stats = {}
    for sp_src, sp_dst in (("train", "train"), ("valid", "val"), ("test", "test")):
        sd = src / sp_src
        if not sd.is_dir():
            continue
        csvs = [p for p in (sd / "_annotation.csv", sd / "_annotations.csv") if p.is_file()] or list(sd.glob("*.csv"))
        cajas = parse_csv_tatuajes(csvs[0]) if csvs else {}
        imgs = sorted(p for p in sd.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
        con = 0
        for img in imgs:
            enlazar(img, yolo_dir / "images" / sp_dst / img.name)
            lbl = yolo_dir / "labels" / sp_dst / f"{img.stem}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            b = cajas.get(img.name, [])
            lbl.write_text("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in b), encoding="utf-8")
            con += 1 if b else 0
            labels_de[img.name] = lbl
        stats[sp_dst] = {"imagenes": len(imgs), "con_tatuaje": con, "negativos": len(imgs) - con}

    yaml_path = ART / "dataset_tattoo.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(yolo_dir),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 1,
                "names": ["tattoo"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print("Dataset YOLO de tatuajes:", stats)
    return yaml_path, yolo_dir, labels_de


    