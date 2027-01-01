# Analizador Unificado de Imágenes de Perfil

Pipeline modular en PyTorch, Ultralytics (YOLO) y OpenCLIP para entrenar y ejecutar modelos de visión por computadora sobre imágenes de perfil y escenas.

Unifica los flujos de:
- **Género y etnia:** clasificadores CNN con búsqueda de hiperparámetros (Optuna) y validación cruzada estratificada de 5 ciclos (con sesgo calibrado para `latinos`).
- **Manos:** CNN multi-cabeza (género de mano, y opcionalmente dedos y grosor con agrupación por persona para evitar fuga de datos).
- **Tatuajes:** detector YOLO (`yolo11n.pt` / `yolo11s.pt`) afinado con Optuna y validación cruzada de 5 ciclos.
- **Vello facial:** CNN con preprocesamiento `CLAHE` en espacio LAB.
- **Accesorios:** CNN multi-clase (con calibración para `necklace`).
- **Análisis general:** detección COCO (`yolov8n.pt`), atributos/contexto zero-shot (`open_clip` RN50), recorte facial con Haar Cascade y salida JSON estructurada.

## Estructura del repositorio

```text
women-men-faces/
├── .gitignore
├── README.md
├── requirements.txt
├── analizador_imagen.py              # CLI / entrypoint
├── accesorios_dataset/               # Dataset de accesorios
├── dataset/                          # Dataset base de género
├── dataset_etnia/                    # Dataset de etnia
├── dataset_manos_dimensiones/        # Dataset de manos (HandInfo.csv + Hands/)
├── tatuaje_dataset/                  # Dataset de detección de tatuajes
├── vellofacial_dataset/              # Dataset de vello facial (data_facial_hair.csv)
└── analizador/
    ├── __init__.py
    ├── config.py                     # Rutas, SEED, DEVICE/AMP, CFG y utilidades
    ├── etiquetas.py                  # Clases, slugs, mapas y prompts CLIP
    ├── datos.py                      # Transforms, datasets y constructores de frames
    ├── entrenamiento.py              # Entrenamiento CV + Optuna, métricas y checkpoints
    ├── tatuajes.py                   # Entrenamiento y carga de YOLO para tatuajes
    └── inferencia.py                 # Clase AnalizadorImagen
```

## Requisitos e instalación

### Entorno local (Linux / WSL2 / macOS)

```bash
git clone https://github.com/gianlucafran/women-men-faces.git
cd women-men-faces

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Google Colab (GPU)

```python
!git clone https://github.com/gianlucafran/women-men-faces.git
%cd /content/women-men-faces
!pip install -q -r requirements.txt --upgrade-strategy only-if-needed
```

> Nota: `analizador_imagen.py` verifica dependencias al inicio salvo que pases `--sin-instalar`. En entornos ya preparados o CI, usa `--sin-instalar`.

## Ejecución

### 1. Solo entrenar todos los modelos

```bash
python analizador_imagen.py --solo-entrenar --sin-instalar
```

### 2. Analizar una imagen (entrena si faltan artefactos)

```bash
python analizador_imagen.py --imagen ruta/a/mike.jpeg --sin-instalar
```

### 3. Guardar el JSON en una ruta específica

```bash
python analizador_imagen.py --imagen ruta/a/mike.jpeg --salida salida/mike.json --sin-instalar
```

### 4. Reentrenar todos los modelos desde cero

```bash
python analizador_imagen.py --imagen ruta/a/mike.jpeg --reentrenar --sin-instalar
```

### Uso desde Python (importando el paquete)

```python
from analizador import AnalizadorImagen

analizador = AnalizadorImagen()
resultado = analizador.analizar("ruta/a/mike.jpeg")
print(resultado["genero_aparente"], resultado["tatuajes_visibles"])
```

## Artefactos generados

Los checkpoints, reportes y salidas se guardan en `runs_analizador/` (ignorado en `.gitignore`):

- `runs_analizador/<modelo>.pt`: pesos, hiperparámetros, cabezas y sesgos calibrados.
- `runs_analizador/tattoo.json`: mejor ciclo y ruta de pesos YOLO de tatuajes.
- `runs_analizador/reportes/*.txt` y `*.png`: reportes de clasificación y matrices de confusión OOF.
- `runs_analizador/<nombre>_analisis.json`: resultado por defecto de la inferencia.

## Configuración rápida

Edita `CFG` y las rutas en `analizador/config.py` para ajustar:

- Ciclos de CV (`N_SPLITS`), pruebas de Optuna (`N_TRIALS`, `TATTOO_TRIALS`) y épocas.
- Límite de muestras por clase en género (`MAX_POR_CLASE_GENERO`) o ruta externa de etnia (`ETNIA_DIR`).
- Umbrales de inferencia (`UMBRAL_BARBA`, `UMBRAL_ACCESORIO`, `UMBRAL_TATUAJE`) y multiplicadores/sesgos.