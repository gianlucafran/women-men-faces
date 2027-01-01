# -*- coding: utf-8 -*-
"""
analizador_imagen.py
Entrypoint del analizador unificado de imágenes de perfil.
"""

import argparse
import json
import sys
from pathlib import Path

if "--sin-instalar" not in sys.argv:
    from analizador.config import asegurar_dependencias

    asegurar_dependencias()

import torch

from analizador.config import AMP, ART, DEVICE, SEED, clonar_repo, set_seed
from analizador.entrenamiento import entrenar_modelos
from analizador.inferencia import AnalizadorImagen


def main():
    ap = argparse.ArgumentParser(description="Analizador unificado de imágenes")
    ap.add_argument("--imagen", help="Ruta a la imagen a analizar")
    ap.add_argument("--salida", help="Ruta del JSON de salida")
    ap.add_argument("--reentrenar", action="store_true", help="Vuelve a entrenar todos los modelos")
    ap.add_argument("--solo-entrenar", action="store_true", help="Solo entrena, no analiza")
    ap.add_argument("--sin-instalar", action="store_true", help="No intenta instalar dependencias")
    args, _ = ap.parse_known_args()

    if not args.solo_entrenar and not args.imagen:
        ap.error("--imagen es obligatorio salvo con --solo-entrenar")

    set_seed(SEED)
    ART.mkdir(parents=True, exist_ok=True)
    print("Dispositivo:", DEVICE, torch.cuda.get_device_name(0) if AMP else "")

    repo = clonar_repo()
    entrenar_modelos(repo, args.reentrenar)
    if args.solo_entrenar:
        print("Entrenamiento terminado.")
        return

    analizador = AnalizadorImagen()
    resultado = analizador.analizar(args.imagen)
    texto = json.dumps(resultado, indent=2, ensure_ascii=False)
    print(texto)

    salida = Path(args.salida) if args.salida else ART / f"{Path(args.imagen).stem}_analisis.json"
    salida.write_text(texto, encoding="utf-8")
    print(f"\nJSON guardado en: {salida}")


if __name__ == "__main__":
    main()