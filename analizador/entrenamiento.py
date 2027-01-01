# -*- coding: utf-8 -*-
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader
from torchvision import models

from .config import AMP, ART, CFG, DEVICE, SEED
from .datos import (
    DatasetImagenes,
    TF_ACCESORIOS,
    TF_ETNIA,
    TF_GENERO,
    TF_INFER,
    TF_MANOS,
    TF_VELLO,
    frame_accesorios,
    frame_etnia,
    frame_genero,
    frame_manos,
    frame_vello,
)
from .etiquetas import ETH_CLASES
from .tatuajes import entrenar_tatuaje

optuna.logging.set_verbosity(optuna.logging.WARNING)


def crear_backbone(arch, pretrained):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        feat = m.fc.in_features
        m.fc = nn.Identity()
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        feat = m.classifier[-1].in_features
        m.classifier = nn.Identity()
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        feat = m.classifier[-1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"Arquitectura desconocida: {arch}")
    return m, feat


class Clasificador(nn.Module):
    """Backbone compartido + una cabeza lineal por atributo."""

    def __init__(self, arch, n_clases, dropout, pretrained=True):
        super().__init__()
        self.backbone, feat = crear_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        self.cabezas = nn.ModuleDict({h: nn.Linear(feat, n) for h, n in n_clases.items()})

    def forward(self, x):
        f = self.drop(torch.flatten(self.backbone(x), 1))
        return {h: cab(f) for h, cab in self.cabezas.items()}


def crear_criterios(frame, heads, n_clases, mult, label_smoothing):
    crit = {}
    for h in heads:
        y = frame[h].to_numpy()
        y = y[y >= 0]
        n = n_clases[h]
        cnt = np.bincount(y, minlength=n).astype(np.float64)
        w = len(y) / (n * np.maximum(cnt, 1.0))
        for idx, m in mult.get(h, {}).items():
            w[idx] *= m
        w = w / w.mean()
        crit[h] = nn.CrossEntropyLoss(
            weight=torch.tensor(w, dtype=torch.float32, device=DEVICE),
            ignore_index=-1,
            label_smoothing=label_smoothing,
        )
    return crit


def calcular_perdida(salidas, Y, heads, criterios):
    total = 0.0
    if criterios is None:
        return total
    for j, h in enumerate(heads):
        y = Y[:, j]
        if (y >= 0).any():
            total = total + criterios[h](salidas[h].float(), y)
    return total


@torch.no_grad()
def evaluar(model, loader, heads, criterios, device, amp):
    model.eval()
    tot, n = 0.0, 0
    ys = {h: [] for h in heads}
    ls = {h: [] for h in heads}
    for x, Y in loader:
        x = x.to(device, non_blocking=True)
        Yd = Y.to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(x)
            loss = calcular_perdida(out, Yd, heads, criterios)
        tot += float(loss) * x.size(0)
        n += x.size(0)
        for j, h in enumerate(heads):
            ys[h].append(Y[:, j].numpy())
            ls[h].append(out[h].float().cpu().numpy())
    yt = {h: np.concatenate(ys[h]) for h in heads}
    lg = {h: np.concatenate(ls[h]) for h in heads}
    yp = {h: lg[h].argmax(axis=1) for h in heads}
    return tot / max(n, 1), yt, yp, lg


def entrenar_fold(tr, va, heads, n_clases, mult, hp, epocas, tfs, trial=None):
    dl_tr = DataLoader(
        DatasetImagenes(tr, heads, tfs[0]),
        batch_size=hp["batch_size"],
        shuffle=True,
        num_workers=CFG["WORKERS"],
        pin_memory=AMP,
    )
    dl_va = DataLoader(
        DatasetImagenes(va, heads, tfs[1]),
        batch_size=hp["batch_size"],
        shuffle=False,
        num_workers=CFG["WORKERS"],
        pin_memory=AMP,
    )
    modelo = Clasificador(hp["arch"], n_clases, hp["dropout"]).to(DEVICE)
    criterios = crear_criterios(tr, heads, n_clases, mult, hp["label_smoothing"])
    opt = torch.optim.AdamW(modelo.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)

    mejor = {"loss": float("inf"), "state": None, "yt": None, "yp": None, "lg": None}
    sin_mejora = 0
    for ep in range(1, epocas + 1):
        modelo.train()
        for x, Y in dl_tr:
            x = x.to(DEVICE, non_blocking=True)
            Y = Y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=AMP):
                loss = calcular_perdida(modelo(x), Y, heads, criterios)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        vloss, yt, yp, lg = evaluar(modelo, dl_va, heads, criterios, DEVICE, AMP)
        if trial is not None:
            trial.report(vloss, step=ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if vloss < mejor["loss"] - CFG["MIN_DELTA"]:
            mejor = {
                "loss": vloss,
                "state": {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()},
                "yt": yt,
                "yp": yp,
                "lg": lg,
            }
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= CFG["PATIENCE"]:
                break
    return mejor


def sugerir_hp(trial):
    return {
        "arch": trial.suggest_categorical("arch", CFG["ARCH_CHOICES"]),
        "batch_size": trial.suggest_categorical("batch_size", CFG["BATCH_CHOICES"]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15),
        "lr": trial.suggest_float("lr", 3e-5, 4e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True),
    }


def hacer_splits(frame, y, grupo_col=None):
    minc = int(pd.Series(y).value_counts().min())
    k = max(2, min(CFG["N_SPLITS"], minc))
    if k < CFG["N_SPLITS"]:
        print(f"  Aviso: clase minoritaria con {minc} muestras; usando {k} ciclos.")
    X = np.zeros((len(y), 1))
    if grupo_col and frame[grupo_col].notna().any():
        g = frame[grupo_col].fillna(-1).to_numpy()
        try:
            return list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(X, y, g))
        except ValueError:
            return list(GroupKFold(k).split(X, y, g))
    return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y))


def metricas(yt, yp, n):
    m = yt >= 0
    if not m.any():
        return 0.0, 0.0
    acc = float((yt[m] == yp[m]).mean())
    f1 = float(f1_score(yt[m], yp[m], labels=list(range(n)), average="macro", zero_division=0))
    return acc, f1


def entrenar_cv(nombre, frame, heads, n_clases, mult, tfs, grupo_col=None):
    frame = frame.reset_index(drop=True)
    print(f"\n######## {nombre.upper()} | {len(frame)} imágenes | cabezas={heads} ########")
    splits = hacer_splits(frame, frame[heads[0]].to_numpy(), grupo_col)
    tr0, va0 = splits[0]

    def objetivo(trial):
        hp = sugerir_hp(trial)
        r = entrenar_fold(
            frame.iloc[tr0], frame.iloc[va0], heads, n_clases, mult, hp, CFG["TUNE_EPOCHS"], tfs, trial
        )
        return r["loss"]

    estudio = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )
    estudio.optimize(objetivo, n_trials=CFG["N_TRIALS"])
    hp = dict(estudio.best_params)
    hp["batch_size"] = int(hp["batch_size"])
    print(f"Mejores hiperparámetros: {hp} | mejor val_loss: {estudio.best_value:.4f}")

    oof = {h: ([], [], []) for h in heads}
    stats = []
    mejor = None
    for k, (tr, va) in enumerate(splits, 1):
        r = entrenar_fold(frame.iloc[tr], frame.iloc[va], heads, n_clases, mult, hp, CFG["FINAL_EPOCHS"], tfs)
        fila = {}
        for h in heads:
            oof[h][0].append(r["yt"][h])
            oof[h][1].append(r["yp"][h])
            oof[h][2].append(r["lg"][h])
            fila[h] = metricas(r["yt"][h], r["yp"][h], n_clases[h])
        stats.append(fila)
        det = " | ".join(f"{h}: acc={a:.3f} f1={f:.3f}" for h, (a, f) in fila.items())
        print(f"Ciclo {k}/{len(splits)} | val_loss={r['loss']:.4f} | {det}")
        if mejor is None or r["loss"] < mejor["loss"]:
            mejor = {**r, "ciclo": k}

    oof = {h: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2])) for h, v in oof.items()}
    print(f"\n=== Estabilidad CV ({len(splits)} ciclos) — {nombre} ===")
    for h in heads:
        a = np.array([s[h][0] for s in stats])
        f = np.array([s[h][1] for s in stats])
        print(f"{h}: exactitud {a.mean():.4f} ± {a.std():.4f} | F1-macro {f.mean():.4f} ± {f.std():.4f}")
    return {
        "hp": hp,
        "state": mejor["state"],
        "oof": oof,
        "heads": heads,
        "n_clases": n_clases,
        "ciclo": mejor["ciclo"],
    }


def calibrar_sesgo(lg, yt, idx, minp, n):
    m = yt >= 0
    lg, yt = lg[m], yt[m]
    mejor_b, mejor_rec = 0.0, -1.0
    for b in np.linspace(0.0, 2.5, 26):
        vec = np.zeros(n, dtype=np.float32)
        vec[idx] = b
        pred = (lg + vec).argmax(axis=1)
        tp = np.sum((pred == idx) & (yt == idx))
        fp = np.sum((pred == idx) & (yt != idx))
        fn = np.sum((pred != idx) & (yt == idx))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        if prec >= minp and rec > mejor_rec:
            mejor_b, mejor_rec = float(b), float(rec)
    vec = np.zeros(n, dtype=np.float32)
    vec[idx] = mejor_b
    print(f"  Sesgo calibrado para clase idx={idx}: {mejor_b:.2f} (recall OOF={max(mejor_rec, 0):.3f})")
    return vec


def informe(yt, yp, nombres):
    m = yt >= 0
    labs = list(range(len(nombres)))
    txt = classification_report(yt[m], yp[m], labels=labs, target_names=nombres, digits=4, zero_division=0)
    cm = confusion_matrix(yt[m], yp[m], labels=labs)
    return txt, cm


def guardar_cm_png(cm, nombres, ruta, titulo):
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, rotation=30, ha="right")
    ax.set_yticks(range(len(nombres)))
    ax.set_yticklabels(nombres)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def reporte_oof(nombre, res, nombres, sesgos):
    carpeta = ART / "reportes"
    carpeta.mkdir(parents=True, exist_ok=True)
    partes = []
    for h in res["heads"]:
        yt, yp, lg = res["oof"][h]
        pred = (lg + sesgos[h]).argmax(axis=1) if h in sesgos else yp
        txt, cm = informe(yt, pred, nombres[h])
        partes.append(f"== {nombre} / {h} (validación cruzada) ==\n{txt}")
        guardar_cm_png(cm, nombres[h], carpeta / f"{nombre}_{h}.png", f"{nombre} / {h} (OOF)")
    texto = "\n".join(partes)
    print(texto)
    (carpeta / f"{nombre}.txt").write_text(texto, encoding="utf-8")


def evaluar_test(nombre, res, df_test, tfs, nombres, sesgos):
    heads = res["heads"]
    m = Clasificador(res["hp"]["arch"], res["n_clases"], res["hp"]["dropout"], pretrained=False).to(DEVICE)
    m.load_state_dict(res["state"])
    dl = DataLoader(DatasetImagenes(df_test, heads, tfs[1]), batch_size=32, shuffle=False, num_workers=CFG["WORKERS"])
    _, yt, _, lg = evaluar(m, dl, heads, None, DEVICE, AMP)
    print(f"\n### TEST {nombre} ###")
    for h in heads:
        pred = (lg[h] + sesgos[h]).argmax(axis=1) if h in sesgos else lg[h].argmax(axis=1)
        print(informe(yt[h], pred, nombres[h])[0])


def guardar_clasificador(nombre, res, nombres, sesgos):
    ck = {
        "state_dict": res["state"],
        "hp": res["hp"],
        "heads": res["heads"],
        "n_clases": res["n_clases"],
        "nombres": nombres,
        "sesgos": {
            h: np.asarray(sesgos.get(h, np.zeros(res["n_clases"][h]))).tolist() for h in res["heads"]
        },
    }
    ruta = ART / f"{nombre}.pt"
    torch.save(ck, ruta)
    print(f"Guardado: {ruta}")


def finalizar(nombre, res, nombres, sesgos, df_test=None, tfs=None):
    reporte_oof(nombre, res, nombres, sesgos)
    if df_test is not None and len(df_test) > 0 and tfs is not None:
        evaluar_test(nombre, res, df_test, tfs, nombres, sesgos)
    guardar_clasificador(nombre, res, nombres, sesgos)


def cargar_clasificador(nombre):
    ruta = ART / f"{nombre}.pt"
    if not ruta.exists():
        return None
    ck = torch.load(ruta, map_location=DEVICE, weights_only=False)
    m = Clasificador(ck["hp"]["arch"], ck["n_clases"], ck["hp"]["dropout"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    m.to(DEVICE).eval()
    ck["m"] = m
    ck["tf"] = TF_INFER[nombre]
    return ck


def entrenar_modelos(repo, reentrenar):
    def falta(nombre):
        return reentrenar or not (ART / f"{nombre}.pt").exists()

    if falta("genero"):
        df, nombres = frame_genero(repo)
        res = entrenar_cv("genero", df, ["genero"], {"genero": 2}, {}, TF_GENERO)
        finalizar("genero", res, {"genero": nombres}, {})

    if falta("etnia"):
        df = frame_etnia(repo)
        n = len(ETH_CLASES)
        idx_lat = ETH_CLASES.index("latinos")
        res = entrenar_cv("etnia", df, ["etnia"], {"etnia": n}, {"etnia": {idx_lat: CFG["LATINOS_BOOST"]}}, TF_ETNIA)
        yt, _, lg = res["oof"]["etnia"]
        sesgos = {"etnia": calibrar_sesgo(lg, yt, idx_lat, CFG["LATINOS_MIN_PRECISION"], n)}
        finalizar("etnia", res, {"etnia": ETH_CLASES}, sesgos)

    if falta("manos"):
        df, heads, nombres = frame_manos(repo)
        n_clases = {h: len(nombres[h]) for h in heads}
        res = entrenar_cv("manos", df, heads, n_clases, {}, TF_MANOS, grupo_col="grupo")
        finalizar("manos", res, nombres, {})

    if falta("vello"):
        df_cv, df_test = frame_vello(repo)
        res = entrenar_cv("vello", df_cv, ["barba"], {"barba": 2}, {}, TF_VELLO)
        finalizar("vello", res, {"barba": ["no_beard", "beard"]}, {}, df_test, TF_VELLO)

    if falta("accesorios"):
        df_cv, df_test, presentes = frame_accesorios(repo)
        n = len(presentes)
        mult, sesgos = {}, {}
        if "necklace" in presentes:
            idx_nk = presentes.index("necklace")
            mult = {"accesorio": {idx_nk: CFG["NECKLACE_MULT"]}}
        res = entrenar_cv("accesorios", df_cv, ["accesorio"], {"accesorio": n}, mult, TF_ACCESORIOS)
        if "necklace" in presentes:
            yt, _, lg = res["oof"]["accesorio"]
            sesgos["accesorio"] = calibrar_sesgo(lg, yt, idx_nk, CFG["NECKLACE_MIN_PRECISION"], n)
        finalizar("accesorios", res, {"accesorio": presentes}, sesgos, df_test, TF_ACCESORIOS)

    if reentrenar or not (ART / "tattoo.json").exists():
        entrenar_tatuaje(repo)