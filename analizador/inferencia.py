# -*- coding: utf-8 -*-
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import CFG, DEVICE
from .entrenamiento import cargar_clasificador
from .etiquetas import (
    ACC_SALIDA,
    ACTIVIDAD,
    ARREGLO,
    CABELLO_COLOR,
    CABELLO_LARGO,
    CABELLO_TENIDO,
    CABELLO_TEXTURA,
    CANAS,
    CEJAS_FORMA,
    CEJAS_GROSOR,
    COLORES,
    COMPLEXION,
    DEDOS_NAMES,
    ESCENARIO,
    ESTADIO,
    ESTILO,
    ETH_DISPLAY,
    ETH_SLUG,
    EXPRESION,
    FILTRO,
    FORMA,
    GEN_SLUG,
    GROSOR_NAMES,
    LABIOS,
    LENTES,
    MANOS_VIS,
    MOMENTO,
    OBJ_YOLO,
    OBJETOS_CLIP,
    OJOS_FORMA,
    OJOS_TAMANO,
    PEINADO,
    PRENDAS,
    ROPA_MARCA,
    ROPA_ROTA,
    SONRISA,
    TATUAJE_CLIP,
    TIPO_FOTO,
    TONO,
    VELLO_TIPO,
)
from .tatuajes import cargar_tatuaje


class AnalizadorImagen:
    def __init__(self):
        import open_clip
        from ultralytics import YOLO

        self.yolo = YOLO("yolov8n.pt")
        self.clip, _, self.clip_pre = open_clip.create_model_and_transforms(
            "RN50", pretrained="openai", device=DEVICE
        )
        self.clip.eval()
        self.clip_tok = open_clip.get_tokenizer("RN50")
        self._txt_cache = {}

        cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        self.cascade = cascade if not cascade.empty() else None

        self.genero = cargar_clasificador("genero")
        self.etnia = cargar_clasificador("etnia")
        self.manos = cargar_clasificador("manos")
        self.vello = cargar_clasificador("vello")
        self.accesorios = cargar_clasificador("accesorios")
        self.tatuaje = cargar_tatuaje()
        faltan = [
            n
            for n, m in [
                ("genero", self.genero),
                ("etnia", self.etnia),
                ("manos", self.manos),
                ("vello", self.vello),
                ("accesorios", self.accesorios),
                ("tatuaje", self.tatuaje),
            ]
            if m is None
        ]
        if faltan:
            raise RuntimeError(f"Faltan modelos entrenados: {faltan}. Ejecuta primero con --solo-entrenar.")
        print(
            "Modelos cargados:",
            {
                "genero": True,
                "etnia": True,
                "manos": self.manos is not None,
                "vello": self.vello is not None,
                "accesorios": self.accesorios is not None,
                "tatuajes": self.tatuaje is not None,
            },
        )

    def _clip(self, pil, prompts, multi=False, umbral=0.25):
        import torch

        with torch.no_grad():
            etiquetas = list(prompts)
            key = tuple(prompts.values())
            if key not in self._txt_cache:
                tok = self.clip_tok(list(prompts.values())).to(DEVICE)
                tf = self.clip.encode_text(tok)
                self._txt_cache[key] = tf / tf.norm(dim=-1, keepdim=True)
            tf = self._txt_cache[key]
            x = self.clip_pre(pil).unsqueeze(0).to(DEVICE)
            imf = self.clip.encode_image(x)
            imf = imf / imf.norm(dim=-1, keepdim=True)
            p = (100.0 * imf @ tf.T).softmax(dim=-1)[0].cpu().numpy()
            if multi:
                return [etiquetas[i] for i, v in enumerate(p) if v >= umbral]
            return etiquetas[int(p.argmax())]

    def _probs(self, clf, img, head):
        import torch

        with torch.no_grad():
            x = clf["tf"](img).unsqueeze(0).to(DEVICE)
            lg = clf["m"](x)[head][0].float().cpu().numpy()
            lg = lg + np.asarray(clf["sesgos"].get(head, [0.0] * len(lg)), dtype=np.float32)
            p = np.exp(lg - lg.max())
            return p / p.sum()

    def _recortar_rostro(self, pil, cvimg, det, h, w):
        if self.cascade is not None:
            gray = cv2.cvtColor(cvimg, cv2.COLOR_BGR2GRAY)
            caras = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if len(caras) > 0:
                x, y, fw, fh = max(caras, key=lambda b: b[2] * b[3])
                ratio = (fw * fh) / (w * h)
                x1, y1 = max(0, int(x - 0.25 * fw)), max(0, int(y - 0.35 * fh))
                x2, y2 = min(w, int(x + 1.25 * fw)), min(h, int(y + 1.15 * fh))
                return pil.crop((x1, y1, x2, y2)), ("alta" if ratio > 0.04 else "media")
        cajas = det.boxes.xyxy.cpu().numpy()
        clases = det.boxes.cls.cpu().numpy()
        personas = [b for b, c in zip(cajas, clases) if self.yolo.names[int(c)] == "person"]
        if personas:
            px1, py1, px2, py2 = max(personas, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            caja = (max(0, int(px1)), max(0, int(py1)), min(w, int(px2)), min(h, int(py1 + 0.45 * (py2 - py1))))
            if caja[2] > caja[0] and caja[3] > caja[1]:
                return pil.crop(caja), "media"
        return None, "baja"

    def _genero(self, img):
        p = self._probs(self.genero, img, "genero")
        nombres = self.genero["nombres"]["genero"]
        probs = {n: round(float(v), 4) for n, v in zip(nombres, p)}
        return GEN_SLUG[nombres[int(p.argmax())]], probs

    def _etnia(self, img):
        p = self._probs(self.etnia, img, "etnia")
        nombres = self.etnia["nombres"]["etnia"]
        probs = {ETH_DISPLAY[c]: round(float(v), 4) for c, v in zip(nombres, p)}
        return ETH_SLUG[nombres[int(p.argmax())]], probs

    def _vello(self, cara):
        if self.vello is not None:
            p = self._probs(self.vello, cara, "barba")
            if p[1] < CFG["UMBRAL_BARBA"]:
                return "ninguno"
            return self._clip(cara, {k: v for k, v in VELLO_TIPO.items() if k != "ninguno"})
        return self._clip(cara, VELLO_TIPO)

    def _atributos_rostro(self, cara):
        ra = {}
        ra["genero_aparente"], ra["genero_probs"] = self._genero(cara)
        ra["etnia"], ra["etnia_probs"] = self._etnia(cara)
        ra["tono_piel_aparente"] = self._clip(cara, TONO)
        ra["forma_cara"] = self._clip(cara, FORMA)
        ra["cabello_color"] = self._clip(cara, CABELLO_COLOR)
        ra["cabello_tenido"] = self._clip(cara, CABELLO_TENIDO)
        ra["cabello_largo"] = self._clip(cara, CABELLO_LARGO)
        ra["cabello_textura"] = self._clip(cara, CABELLO_TEXTURA)
        ra["ojos_forma"] = self._clip(cara, OJOS_FORMA)
        ra["ojos_tamano"] = self._clip(cara, OJOS_TAMANO)
        ra["labios"] = self._clip(cara, LABIOS)
        ra["sonrisa"] = self._clip(cara, SONRISA)
        ra["expresion"] = self._clip(cara, EXPRESION)
        ra["vello_facial"] = self._vello(cara)
        ra["lentes_cara"] = self._clip(cara, LENTES)
        ra["canas"] = self._clip(cara, CANAS)
        ra["peinado"] = self._clip(cara, PEINADO)
        ra["cejas_grosor"] = self._clip(cara, CEJAS_GROSOR)
        ra["cejas_forma"] = self._clip(cara, CEJAS_FORMA)
        return ra

    @staticmethod
    def _es_blanco_negro(cvimg):
        hsv = cv2.cvtColor(cvimg, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 1])) < 15.0

    def analizar(self, ruta):
        ruta = Path(ruta)
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el archivo: {ruta}")
        pil = Image.open(ruta).convert("RGB")
        cvimg = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        h, w = cvimg.shape[:2]

        det = self.yolo(cvimg, verbose=False)[0]
        clases = [self.yolo.names[int(c)] for c in det.boxes.cls.cpu().numpy()]
        n_personas = clases.count("person")
        compania = ["en_grupo"] if n_personas > 1 else ["a_solas"]
        if any(c in clases for c in ("dog", "cat", "bird", "horse")):
            compania.append("con_mascota")
        objetos = sorted({OBJ_YOLO[c] for c in clases if c in OBJ_YOLO})
        accesorios = ["mochila_o_bolso"] if any(c in clases for c in ("backpack", "handbag", "suitcase")) else []

        cara, conf_rostro = self._recortar_rostro(pil, cvimg, det, h, w)
        rostro = cara is not None
        ra = self._atributos_rostro(cara) if rostro else {}

        manos_vis = self._clip(pil, MANOS_VIS)
        dedos, grosor, genero_mano = "no_visible", "no_visible", "no_visible"
        if manos_vis == "si":
            pg = self._probs(self.manos, pil, "genero_mano")
            genero_mano = self.manos["nombres"]["genero_mano"][int(pg.argmax())]
            if "y_dedos" in self.manos["heads"]:
                dedos = DEDOS_NAMES[int(self._probs(self.manos, pil, "y_dedos").argmax())]
                grosor = GROSOR_NAMES[int(self._probs(self.manos, pil, "y_grosor").argmax())]

        if self.tatuaje is not None:
            r = self.tatuaje.predict(source=str(ruta), conf=CFG["UMBRAL_TATUAJE"], imgsz=640, verbose=False)[0]
            tatuaje = "si" if len(r.boxes) > 0 else "no"
        else:
            tatuaje = self._clip(pil, TATUAJE_CLIP)

        lentes_acc = None
        if self.accesorios is not None:
            p = self._probs(self.accesorios, pil, "accesorio")
            nombres = self.accesorios["nombres"]["accesorio"]
            for i in np.argsort(-p):
                if p[i] < CFG["UMBRAL_ACCESORIO"]:
                    break
                c = nombres[int(i)]
                if c == "sunglasses":
                    lentes_acc = "de_sol"
                elif c == "glasses":
                    lentes_acc = lentes_acc or "graduados"
                elif c in ACC_SALIDA:
                    accesorios.append(ACC_SALIDA[c])
            accesorios = list(dict.fromkeys(accesorios))
        lentes = lentes_acc or ra.get("lentes_cara", "no_visible")

        filtros = []
        if self._es_blanco_negro(cvimg):
            filtros.append("blanco_y_negro")
        filtro_clip = self._clip(pil, FILTRO)
        if filtro_clip != "natural":
            filtros.append(filtro_clip)
        presencia = "evidente" if filtros else "no_se_aprecia"

        escenario = self._clip(pil, ESCENARIO, multi=True, umbral=0.20) or ["fondo_neutro"]
        actividad = self._clip(pil, ACTIVIDAD, multi=True, umbral=0.20) or ["posando"]
        momento = self._clip(pil, MOMENTO, multi=True, umbral=0.25) or ["interior"]
        tipo_foto = self._clip(pil, TIPO_FOTO)
        objetos = sorted(set(objetos) | set(self._clip(pil, OBJETOS_CLIP, multi=True, umbral=0.25)))
        colores = self._clip(pil, COLORES, multi=True, umbral=0.25) or ["no_visible"]
        prendas = self._clip(pil, PRENDAS, multi=True, umbral=0.25) or ["no_visible"]
        arreglo = self._clip(pil, ARREGLO)
        complexion = self._clip(pil, COMPLEXION)
        estilo = self._clip(pil, ESTILO)
        ropa_marca = self._clip(pil, ROPA_MARCA)
        ropa_rota = self._clip(pil, ROPA_ROTA)
        estadio = self._clip(pil, ESTADIO)

        return {
            "revisar": (not rostro) or n_personas == 0,
            "genero_aparente": ra.get("genero_aparente", "no_visible"),
            "genero_probs": ra.get("genero_probs", {}),
            "etnia": ra.get("etnia", "no_visible"),
            "etnia_probs": ra.get("etnia_probs", {}),
            "tono_piel_aparente": ra.get("tono_piel_aparente", "no_visible"),
            "estadio_socioeconomico_aparente": estadio,
            "complexion": complexion,
            "forma_cara": ra.get("forma_cara", "no_visible"),
            "cabello_color": ra.get("cabello_color", "no_visible"),
            "cabello_tenido": ra.get("cabello_tenido", "no_visible"),
            "cabello_largo": ra.get("cabello_largo", "no_visible"),
            "canas": ra.get("canas", "no_visible"),
            "cabello_textura": ra.get("cabello_textura", "no_visible"),
            "peinado": ra.get("peinado", "no_visible"),
            "cejas_grosor": ra.get("cejas_grosor", "no_visible"),
            "cejas_forma": ra.get("cejas_forma", "no_visible"),
            "ojos_forma": ra.get("ojos_forma", "no_visible"),
            "ojos_tamano": ra.get("ojos_tamano", "no_visible"),
            "labios": ra.get("labios", "no_visible"),
            "sonrisa": ra.get("sonrisa", "no_visible"),
            "vello_facial": ra.get("vello_facial", "no_visible"),
            "lentes": lentes,
            "manos": {"visibles": manos_vis, "genero": genero_mano, "dedos": dedos, "grosor": grosor},
            "tatuajes_visibles": tatuaje,
            "estilo": estilo,
            "arreglo": arreglo,
            "colores": colores,
            "prendas": prendas,
            "ropa": {"marca_reconocida": ropa_marca, "rota": ropa_rota},
            "escenario": escenario,
            "actividad": actividad,
            "compania": compania,
            "momento": momento,
            "accesorios": accesorios,
            "observado": {
                "expresion": ra.get("expresion", "no_visible"),
                "tipo_de_foto": tipo_foto,
                "objetos": objetos,
            },
            "filtro": {"presencia": presencia, "tipo": filtros},
            "confianza": {"rostro": conf_rostro, "contexto": "alta" if escenario else "baja"},
        }