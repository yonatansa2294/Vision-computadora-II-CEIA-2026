"""
Recorta el campo circular del ocular en imagenes de microscopio (x400),
eliminando los bordes negros. Mantiene la estructura de carpetas de entrada.

Metodo:
  1. Escala de grises + desenfoque.
  2. Umbral (Otsu, o fijo con --thresh) para separar el campo iluminado del negro.
  3. Cierre morfologico y contorno de mayor area -> circulo minimo envolvente.
  4. Recorte cuadrado alrededor del circulo; opcionalmente pinta de negro
     las esquinas fuera del circulo (--mask).
  Si el contorno detectado es demasiado chico o ya ocupa toda la imagen,
  la imagen se copia sin cambios y se registra en el reporte.

Uso:
  python crop_ocular.py --src Dataset_400x --dst Dataset_400x_crop
  python crop_ocular.py --src Dataset_400x --dst out --mask --margin 0.02 --preview 20
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def detect_circle(img, thresh=None):
    """Detecta el círculo iluminado del ocular y devuelve (cx, cy, r, fraccion_area) en escala original."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    
    # Reduce la imagen a máx. 800 px para acelerar operaciones morfológicas y suavizar ruido del sensor
    scale = 800.0 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale < 1 else gray.copy()
    scale = min(scale, 1.0)
    small = cv2.GaussianBlur(small, (7, 7), 0)

    # Binariza: separa el círculo iluminado (blanco=255) del fondo oscuro exterior (negro=0)
    if thresh is None:
        _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(small, thresh, 255, cv2.THRESH_BINARY)

    # Limpieza morfológica con disco de 25x25 px:
    # - MORPH_CLOSE: rellena huecos oscuros internos (ej. microalgas densas o burbujas)
    # - MORPH_OPEN: elimina motas brillantes aisladas fuera del ocular
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    # Busca contornos externos y ajusta el círculo mínimo envolvente sobre el de mayor área
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    
    # Reeescala coordenadas y radio al tamaño original y calcula qué porcentaje del encuadre ocupa
    return cx / scale, cy / scale, r / scale, cv2.contourArea(c) / (small.shape[0] * small.shape[1])


def pad_square(img):
    """Rellena con bordes negros centrados hasta formar un cuadrado (evita que YOLO recorte los bordes)."""
    h, w = img.shape[:2]
    s = max(h, w)
    t, l = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, t, s - h - t, l, s - w - l, cv2.BORDER_CONSTANT, value=0)


def crop_image(img, margin=0.0, mask_outside=False, thresh=None,
               min_area=0.15, max_area=0.97):
    """Recorta el campo ocular validando que el área detectada sea razonable; devuelve (imagen, estado)."""
    det = detect_circle(img, thresh)
    if det is None:
        return pad_square(img), "sin_contorno"
    cx, cy, r, area_frac = det
    
    # Filtros de seguridad: si el círculo es diminuto (reflejo) o cubre casi toda la foto, no recorta
    if area_frac < min_area:
        return pad_square(img), f"area_chica({area_frac:.2f})"
    if area_frac > max_area:
        return pad_square(img), f"sin_borde_negro({area_frac:.2f})"

    h, w = img.shape[:2]
    r = r * (1.0 + margin)
    out = img.copy()
    
    # Si --mask está activo, pone en negro puro (0) las esquinas fuera del círculo ocular
    if mask_outside:
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (int(round(cx)), int(round(cy))), int(round(r)), 255, -1)
        out[m == 0] = 0

    # Recorta el rectángulo delimitador del círculo sin salirse de los bordes de la foto
    x0, y0 = max(0, int(round(cx - r))), max(0, int(round(cy - r)))
    x1, y1 = min(w, int(round(cx + r))), min(h, int(round(cy + r)))
    return pad_square(out[y0:y1, x0:x1]), "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Carpeta raiz del dataset original")
    ap.add_argument("--dst", required=True, help="Carpeta de salida")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="Margen relativo al radio (0.02 = 2%%). Negativo recorta mas.")
    ap.add_argument("--mask", action="store_true",
                    help="Pintar de negro lo que queda fuera del circulo")
    ap.add_argument("--thresh", type=int, default=None,
                    help="Umbral fijo 0-255 (por defecto Otsu)")
    ap.add_argument("--preview", type=int, default=0,
                    help="Genera una grilla con N pares antes/despues en dst/_preview.jpg")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    print(f"{len(files)} imagenes encontradas en {src}")

    rows, pairs = [], []
    for n, p in enumerate(files, 1):
        if n % 25 == 0 or n == len(files):
            print(f"  {n}/{len(files)}", flush=True)
        rel = p.relative_to(src)
        out_p = dst / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        
        # Lectura segura con NumPy para soportar rutas con tildes/espacios
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            rows.append([str(rel), "no_legible", "", ""])
            shutil.copy2(p, out_p)
            continue
            
        out, status = crop_image(img, args.margin, args.mask, args.thresh)
        ok, buf = cv2.imencode(p.suffix, out)
        buf.tofile(str(out_p))
        rows.append([str(rel), status, f"{img.shape[1]}x{img.shape[0]}",
                     f"{out.shape[1]}x{out.shape[0]}"])
                     
        # Almacena miniaturas de 256x256 px para construir la imagen de control (_preview.jpg)
        if args.preview:
            pairs.append((cv2.resize(img, (256, 256)), cv2.resize(out, (256, 256))))

    # Exporta auditoría completa de recortes para revisar manualmente los casos "no-ok"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "_crop_report.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["archivo", "estado", "tam_original", "tam_recorte"])
        wr.writerows(rows)

    n_ok = sum(r[1] == "ok" for r in rows)
    print(f"Recortadas: {n_ok}/{len(rows)}. Revisar las no-ok en {dst/'_crop_report.csv'}")
    for r in rows:
        if r[1] != "ok":
            print("  ", r[1], "->", r[0])

    # Construye mosaico comparativo (antes | después) en 4 columnas con muestra aleatoria fija
    if args.preview and pairs:
        sel = random.Random(0).sample(pairs, min(args.preview, len(pairs)))
        tiles = [np.hstack([a, b]) for a, b in sel]
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imencode(".jpg", grid)[1].tofile(str(dst / "_preview.jpg"))
        print(f"Vista previa: {dst/'_preview.jpg'} (izq. original, der. recorte)")


if __name__ == "__main__":
    main()
