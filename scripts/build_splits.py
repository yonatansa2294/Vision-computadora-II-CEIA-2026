"""
Construye datasets de clasificacion para Ultralytics YOLO (formato carpeta por
clase) con validacion cruzada estratificada de K particiones.

Entrada: carpeta con una subcarpeta por familia (p.ej. "Familia 12/", "12/").
Las carpetas cuyo nombre contenga "multiclase" o "descarte" se excluyen
(configurable con --exclude).

Variantes generadas:
  A : familias con >= --min-count imagenes como clases propias y el resto
      agrupado en la clase "Otras".
  B : solo familias con >= --min-count imagenes (el resto se descarta).

Salida:
  dst/A/fold_0/train/<clase>/*.jpg   dst/A/fold_0/val/<clase>/*.jpg   ...
  dst/B/fold_0/...
  dst/splits.csv      (manifiesto: variante, fold, split, clase, familia, archivo)
  dst/classes.json    (clases por variante, conteos y familias agrupadas)

La aumentacion offline (--rot90) se aplica SOLO a train, despues del split:
agrega copias rotadas 90/180/270 grados. Val nunca se aumenta.

Para evitar fuga de datos entre fotos del mismo preparado/campo, pasar
--groups grupos.csv (columnas: archivo,grupo; archivo relativo a --src).
Las imagenes del mismo grupo quedan siempre en la misma particion.

Uso:
  python build_splits.py --src Dataset_400x_crop --dst cls_dataset
  python build_splits.py --src Dataset_400x_crop --dst cls_dataset --min-count 5 --k 5 --rot90
"""
import argparse
import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# Extensiones de imagen aceptadas y mapeo de ángulos a constantes de rotación de OpenCV
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ROTS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def class_name(folder):
    """Normaliza el nombre de carpeta a formato estándar ('12_Chaetoceraceae' o 'F12')."""
    # Caso 1: formato "numero_Nombre" -> rellena número a 2 dígitos para orden alfabético consistente
    m = re.match(r"^(\d+)[_\- ]+([A-Za-z]\w*)$", folder.strip())
    if m:
        return f"{int(m.group(1)):02d}_{m.group(2)}"
    # Caso 2: solo contiene un número (ej. "Familia 12") -> lo convierte en "F12"
    m = re.search(r"(\d+)", folder)
    if m:
        return f"F{int(m.group(1)):02d}"
    # Caso 3: texto libre -> limpia caracteres especiales
    return re.sub(r"\W+", "_", folder).strip("_")


def collect(src, exclude):
    """Recorre las subcarpetas de src y recolecta pares (ruta_imagen, nombre_familia)."""
    items = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        # Omite carpetas descartadas o de detección multiclase
        if any(e in d.name.lower() for e in exclude):
            print(f"  excluida: {d.name}")
            continue
        fam = class_name(d.name)
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                items.append((p, fam))
    return items


def write_img(src_p, dst_p, rot=None):
    """Copia la imagen al destino o la guarda rotada usando buffers de NumPy (soporta tildes/espacios)."""
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if rot is None:
        shutil.copy2(src_p, dst_p)
        return
    # Lectura/escritura vía np.fromfile/tofile para evitar errores de codificación de rutas en Windows
    img = cv2.imdecode(np.fromfile(str(src_p), np.uint8), cv2.IMREAD_COLOR)
    cv2.imencode(dst_p.suffix, cv2.rotate(img, ROTS[rot]))[1].tofile(str(dst_p))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--min-count", type=int, default=5,
                    help="Minimo de imagenes para que una familia sea clase propia")
    ap.add_argument("--k", type=int, default=5, help="Numero de particiones")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rot90", action="store_true",
                    help="Agregar copias rotadas 90/180/270 solo en train")
    ap.add_argument("--groups", default=None, help="CSV archivo,grupo para split por grupo")
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--exclude", default="multiclase,descarte")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    # Validación matemática: si min_count < k, alguna partición de validación quedaría con 0 imágenes de esa clase
    if args.min_count < args.k:
        raise SystemExit(f"--min-count ({args.min_count}) debe ser >= --k ({args.k}): "
                         "cada clase necesita al menos una imagen de val por particion.")
    if dst.exists():
        raise SystemExit(f"{dst} ya existe; borrala o elegi otra salida.")

    # Recolecta inventario y separa familias mayoritarias (>= min_count) de minoritarias (< min_count)
    items = collect(src, [e.strip().lower() for e in args.exclude.split(",") if e.strip()])
    counts = Counter(f for _, f in items)
    major = sorted(f for f, c in counts.items() if c >= args.min_count)
    minor = sorted(f for f, c in counts.items() if c < args.min_count)
    print(f"\n{len(items)} imagenes en {len(counts)} familias")
    print(f"Mayoritarias (>= {args.min_count}): {len(major)} -> {sum(counts[f] for f in major)} imgs")
    print(f"Minoritarias: {len(minor)} -> {sum(counts[f] for f in minor)} imgs: {minor}")

    # Carga mapa opcional de grupos (ej. fotos del mismo portaobjetos) para evitar fuga de datos
    groups_map = None
    if args.groups:
        with open(args.groups, encoding="utf-8") as f:
            groups_map = {Path(r["archivo"]).as_posix(): r["grupo"] for r in csv.DictReader(f)}

    manifest, classes_info = [], {}
    for var in [v.strip().upper() for v in args.variants.split(",")]:
        # Construye tuplas (ruta, clase_asignada, familia_real) según la variante
        if var == "A":
            # Reetiqueta las familias minoritarias bajo la clase común "Otras"
            data = [(p, f if f in major else "Otras", f) for p, f in items]
            if sum(counts[f] for f in minor) < args.k:
                print("  aviso: 'Otras' tiene menos de k imagenes; se omite en A")
                data = [d for d in data if d[1] != "Otras"]
        elif var == "B":
            # Conserva exclusivamente las familias con suficientes muestras
            data = [(p, f, f) for p, f in items if f in major]
        else:
            raise SystemExit(f"Variante desconocida: {var}")

        # Registra metadatos de clases para guardarlo luego en classes.json
        y = np.array([c for _, c, _ in data])
        cls_counts = Counter(y.tolist())
        classes_info[var] = {"clases": dict(sorted(cls_counts.items())),
                             "agrupadas_en_Otras": minor if var == "A" else [],
                             "descartadas": minor if var == "B" else []}
        print(f"\nVariante {var}: {len(cls_counts)} clases, {len(data)} imagenes")

        # Selecciona particionador estratificado (con o sin restricción de grupos)
        if groups_map is not None:
            g = [groups_map.get(p.relative_to(src).as_posix(), p.as_posix()) for p, _, _ in data]
            splitter = StratifiedGroupKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
            folds = splitter.split(np.zeros(len(y)), y, g)
        else:
            splitter = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
            folds = splitter.split(np.zeros(len(y)), y)

        # Genera estructura de carpetas train/ y val/ por cada fold
        for fi, (tr, va) in enumerate(folds):
            root = dst / var / f"fold_{fi}"
            for split, idxs in (("train", tr), ("val", va)):
                for i in idxs:
                    p, cls, fam = data[i]
                    # Anteponemos la familia original al nombre para evitar colisiones dentro de "Otras"
                    name = f"{fam}__{p.stem}{p.suffix.lower()}"
                    write_img(p, root / split / cls / name)
                    manifest.append([var, fi, split, cls, fam, p.relative_to(src).as_posix(), "orig"])
                    
                    # Aumentación offline: se aplica ÚNICAMENTE en train para no contaminar val
                    if split == "train" and args.rot90:
                        for r in ROTS:
                            write_img(p, root / split / cls / f"{fam}__{p.stem}_r{r}{p.suffix.lower()}", r)
                            manifest.append([var, fi, split, cls, fam,
                                             p.relative_to(src).as_posix(), f"rot{r}"])
                            
            # Verifica que ninguna clase haya quedado vacía en validación (requisito de Ultralytics)
            missing = set(cls_counts) - {d.name for d in (root / "val").iterdir()}
            if missing:
                print(f"  aviso fold_{fi}: clases sin imagenes de val: {sorted(missing)}")
            print(f"  fold_{fi}: train={len(tr)} val={len(va)}")

    # Guarda manifiesto detallado (splits.csv) y resumen estructural (classes.json)
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "splits.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["variante", "fold", "split", "clase", "familia", "archivo", "copia"])
        wr.writerows(manifest)
    meta = {"min_count": args.min_count, "k": args.k, "seed": args.seed,
            "rot90": args.rot90, "conteo_familias": dict(sorted(counts.items())),
            "variantes": classes_info}
    (dst / "classes.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nListo: {dst}  (manifiesto en splits.csv, clases en classes.json)")


if __name__ == "__main__":
    main()
