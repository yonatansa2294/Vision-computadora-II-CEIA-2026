"""Demo de clasificación de microalgas x400 (Gradio).

Flujo: foto del microscopio -> recorte del ocular (mismo crop_ocular.py del
entrenamiento) -> reducción a 384 px -> YOLO-cls -> familia + top-3.

Uso:
  python demo_app.py --weights runs/B_E2_img320_yolov8s-cls_f0/weights/best.pt --imgsz 320 --share
  python demo_app.py --weights best.pt --examples carpeta_con_fotos
"""
import argparse
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

# Importa exactamente la misma función de recorte utilizada durante la preparación del dataset
from crop_ocular import crop_image

MAX_SIDE = 384  # Mismo límite de resolución aplicado antes de entrenar


def pretty(name):
    """Formatea etiquetas internas para la interfaz: '27_Ceratiaceae' -> 'Ceratiaceae (27)'."""
    num, _, fam = name.partition("_")
    return f"{fam} ({num})" if fam and num.isdigit() else name


def preprocess(rgb):
    """Replica el pipeline de preprocesamiento del entrenamiento sobre una foto nueva."""
    # Gradio entrega imágenes en formato RGB; OpenCV trabaja en BGR
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    
    # Detecta el círculo del ocular, recorta los bordes y enmascara en negro el exterior
    crop, estado = crop_image(bgr, mask_outside=True)
    
    # Reduce a 384 px máximo si la imagen recortada supera ese tamaño
    s = max(crop.shape[:2])
    if s > MAX_SIDE:
        crop = cv2.resize(crop, (MAX_SIDE, MAX_SIDE), interpolation=cv2.INTER_AREA)
    return crop, estado


def build(weights, imgsz, conf_min, examples):
    """Construye la interfaz web de Gradio cargando el modelo entrenado en memoria."""
    model = YOLO(weights)
    names = model.names
    
    # Ejecuta una inferencia vacía de calentamiento (warm-up) para inicializar la GPU/CPU
    # y evitar que la primera foto real mida un tiempo artificialmente alto
    model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)

    def classify(rgb):
        """Ejecuta preprocesamiento, inferencia y formateo de resultados para una imagen subida."""
        if rgb is None:
            return None, {}, ""
        
        # 1. Preprocesamiento (recorte circular + escalado)
        crop, estado = preprocess(rgb)
        
        # 2. Inferencia y medición precisa de latencia en milisegundos
        t0 = time.perf_counter()
        r = model.predict(crop, imgsz=imgsz, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        
        # 3. Extrae probabilidades y ordena las 3 familias más probables (Top-3)
        p = r.probs.data.cpu().numpy()
        top = np.argsort(p)[::-1][:3]
        scores = {pretty(names[int(i)]): float(p[i]) for i in top}
        best, conf = pretty(names[int(top[0])]), float(p[top[0]])
        
        # 4. Aplica filtro de incertidumbre: alerta si la confianza cae debajo del umbral (ej. 50 %)
        if conf >= conf_min:
            msg = f"### Familia: **{best}**  \nconfianza {conf:.0%}"
        else:
            msg = (f"### Resultado incierto ({conf:.0%} < {conf_min:.0%})  \n"
                   f"Candidata más probable: {best}. Puede ser una familia no entrenada "
                   "o una muestra multiclase: revisar manualmente.")
        msg += f"  \n\nRecorte del ocular: `{estado}` · inferencia {ms:.1f} ms · imgsz {imgsz}"
        
        # Convierte el recorte de vuelta a RGB para mostrarlo correctamente en Gradio
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), scores, msg

    # Diseño de la interfaz visual en bloques
    with gr.Blocks(title="Microalgas x400 - YOLO-cls") as demo:
        gr.Markdown("## Clasificación de microalgas (x400) · Piura\n"
                    f"Modelo: `{Path(weights).parent.parent.name}` · "
                    f"{len(names)} familias · umbral de confianza {conf_min:.0%}")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Foto del microscopio")
            crop = gr.Image(type="numpy", label="Recorte del ocular (entrada al modelo)")
        with gr.Row():
            lab = gr.Label(num_top_classes=3, label="Top-3 familias")
            txt = gr.Markdown()
            
        # Permite clasificar tanto al pulsar el botón como inmediatamente al subir/soltar una imagen
        btn = gr.Button("Clasificar", variant="primary")
        btn.click(classify, inp, [crop, lab, txt])
        inp.upload(classify, inp, [crop, lab, txt])
        
        # Carga galería interactiva de ejemplos (fotos de validación nunca vistas en entrenamiento)
        if examples:
            files = sorted(p for p in Path(examples).rglob("*")
                           if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})
            if files:
                gr.Examples([[str(f)] for f in files], inp, [crop, lab, txt], classify,
                            run_on_click=True, examples_per_page=14,
                            label="Ejemplos (validación, no vistos en entrenamiento)")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.5, help="umbral de confianza para 'incierto'")
    ap.add_argument("--examples", default=None, help="carpeta con fotos de ejemplo")
    ap.add_argument("--share", action="store_true", help="enlace público temporal (Colab)")
    a = ap.parse_args()
    build(a.weights, a.imgsz, a.conf, a.examples).launch(share=a.share)
