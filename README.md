# Clasificación de microalgas (x400) con YOLO

Trabajo práctico final de **Visión por Computadora II** (CEIA, FIUBA).

Comparamos **YOLOv8, YOLO11 y YOLO26** en sus variantes *nano* y *small* para clasificar familias de microalgas en fotos de microscopio óptico a 400 aumentos, tomadas de muestras de la costa de Piura (Perú). Elegimos estas tres versiones porque todas tienen soporte documentado para desplegarse en el microcontrolador **STM32N6**, que es la meta de una etapa futura.

**Resultado principal:** YOLOv8s-cls obtuvo el mejor desempeño, con **top‑1 = 0,709 ± 0,031** y **F1 macro = 0,550 ± 0,079** (validación cruzada de 5 folds, 14 familias).

![F1 macro vs latencia](docs/figs/f1_vs_latencia.png)

## Contenido

| Ruta | Qué hace |
|---|---|
| `scripts/crop_ocular.py` | Detecta el círculo del ocular (umbral de Otsu, contorno mayor, círculo mínimo), pone en negro lo que queda fuera y completa la imagen a cuadrado. |
| `scripts/build_splits.py` | Arma 5 particiones estratificadas en el formato de clasificación de Ultralytics (variantes A y B), con rotaciones offline opcionales en train. |
| `scripts/demo_app.py` | App Gradio: foto del microscopio → recorte → familia + top‑3, o "incierto" si la confianza está por debajo de un umbral. |
| `notebooks/01_clasificacion_yolo.ipynb` | Pipeline completo en Google Colab: recorte, particiones, entrenamiento de los 6 modelos, ablación, variante A y figuras. |
| `notebooks/02_demo.ipynb` | Lanza la demo en Colab con el `best.pt` guardado en Drive. |
| `docs/figs/` | Figuras de resultados. |
| `paper/` | Informe en formato IEEE (LaTeX, `main.tex` + `figs/`). |

## Dataset

[Dataset_400x en Google Drive](https://drive.google.com/drive/folders/15zWVhMguWsGpymtYRrvKeT2PI7rnSeQh?usp=sharing): una carpeta por familia (`NN_Familia`), más `32_Multiclase` y `99_Descarte`.

- **261 imágenes en 27 familias** (sin contar Multiclase ni Descarte). La distribución es muy desbalanceada: 14 familias tienen 5 o más imágenes (237 en total) y 13 tienen entre 1 y 3 (24 en total).
- **Variante B:** solo las 14 familias con 5 o más imágenes. Es la variante principal.
- **Variante A:** las mismas 14 más una clase `Otras` que agrupa las 13 familias minoritarias.
- Multiclase y Descarte quedan fuera de la clasificación. Multiclase se reserva para una futura etapa de detección.

![Distribución de familias](docs/figs/dist_familias.png)

## Método

1. **Recorte del ocular** con máscara negra y padding cuadrado. El negro coincide con el fondo natural del ocular y evita que el recorte central de YOLO-cls corte la muestra.
2. **Reducción** a 384 px de lado máximo. El entrenamiento pasó de unos 17 minutos a menos de 1 minuto por corrida.
3. **Validación cruzada estratificada de 5 folds** (semilla 42).
4. **Aumento solo en train:**
   - rotaciones de 90, 180 y 270° generadas offline (×4), porque el aumento de clasificación de Ultralytics no rota;
   - volteos horizontal y vertical;
   - variación de brillo y saturación.
5. **Fine‑tuning** desde pesos preentrenados en ImageNet. Hiperparámetros:
   - `imgsz=224`, `epochs=60`, `patience=15`, `batch=64`;
   - `auto_augment=None`, `erasing=0`, `hsv_s=0.2`, `hsv_v=0.3`, `fliplr=0.5`, `flipud=0.5`.
6. **Métricas:**
   - F1 macro (métrica principal, por el desbalance) y top‑1;
   - F1 por familia;
   - parámetros, GFLOPs y latencia con lote 1 (mediana).

Hardware: NVIDIA T4 en Google Colab. Ultralytics 8.4.

## Resultados (variante B, media ± desvío en 5 folds)

| Modelo | Params (M) | GFLOPs | Top‑1 | F1 macro | ms/img |
|---|---:|---:|---:|---:|---:|
| **YOLOv8s** | 5,10 | 1,54 | **0,709 ± 0,031** | **0,550 ± 0,079** | 3,3 |
| YOLO26s | 5,46 | 1,49 | 0,688 ± 0,055 | 0,525 ± 0,080 | 4,7 |
| YOLOv8n | 1,46 | 0,41 | 0,663 ± 0,063 | 0,502 ± 0,071 | 3,0 |
| YOLO26n | 1,55 | 0,40 | 0,658 ± 0,051 | 0,497 ± 0,036 | 6,6 |
| YOLO11n | 1,55 | 0,40 | 0,641 ± 0,051 | 0,480 ± 0,059 | 5,2 |
| YOLO11s | 5,46 | 1,49 | 0,667 ± 0,023 | 0,467 ± 0,050 | 6,0 |

- Repetido en otra GPU (L4 vs T4), el F1 macro varió como máximo 0,025, por debajo del desvío entre folds. El orden de los modelos se mantuvo.
- En GPU con lote 1, la latencia depende sobre todo del costo fijo de cada operación, no de los GFLOPs. Para el STM32N6, la métrica de costo relevante son los GFLOPs.

### Ablación sobre YOLOv8s

| Exp. | Cambio | Top‑1 | F1 macro |
|---|---|---:|---:|
| E1 | Base, 224 px | 0,709 | 0,550 |
| E2 | 320 px | 0,717 | 0,554 |
| E3 | 320 px + dropout | 0,713 | 0,549 |
| E4 | 320 px + dropout + congelar las primeras 5 capas del backbone | 0,726 | 0,539 |

Las cuatro configuraciones difieren menos que un desvío entre folds. El modelo está limitado por la cantidad de datos, no por su capacidad. Las curvas de pérdida lo confirman: la pérdida de validación toca su mínimo entre las épocas 3 y 7.

![Curvas de pérdida](docs/figs/loss_train_val_B.png)

### Variante A vs B

| Variante | Top‑1 | F1 macro | F1 de las 4 mayoritarias | F1 de `Otras` |
|---|---:|---:|---:|---:|
| B (14 familias) | 0,709 | 0,550 | 0,739 | — |
| A (14 + Otras) | 0,644 | 0,510 | 0,712 | 0,275 |

Agrupar las familias raras en `Otras` empeora todas las métricas. Por eso proponemos entrenar con las 14 familias y marcar como "incierta" toda predicción con baja confianza.

### Errores por familia

45 de los 67 errores quedan dentro del mismo grupo taxonómico (diatomeas o dinoflagelados):
- en los dinoflagelados el efecto es marcado: 12 de 18 errores, frente a un 31 % esperable al azar (Ceratiaceae ↔ Protoperidiniaceae, Dinophysiaceae hacia ambas);
- en las diatomeas es débil: 33 de 49 errores, frente a un 62 % esperable, con confusiones sistemáticas como Hemiaulaceae → Rhizosoleniaceae.

![Matriz de confusión](docs/figs/confusion_agregada.png)
![F1 por familia](docs/figs/f1_por_clase.png)

## Cómo reproducir

### En Google Colab (recomendado)

1. Copiá `Dataset_400x/` y `scripts/` a `MyDrive/Microalgas/`.
2. Abrí `notebooks/01_clasificacion_yolo.ipynb` con un runtime de GPU y ejecutá los bloques en orden. Los resultados (`runs/`, CSV, `best.pt` y figuras) quedan en `MyDrive/Microalgas/runs/`.
3. Para la demo, abrí `notebooks/02_demo.ipynb`.

### En local

```bash
git clone https://github.com/yonatansa2294/Vision-computadora-II-CEIA-2026.git
cd Vision-computadora-II-CEIA-2026
pip install -r requirements.txt
python scripts/crop_ocular.py --src Dataset_400x --dst Dataset_400x_crop --mask --preview 20
python scripts/build_splits.py --src Dataset_400x_crop --dst cls_dataset --min-count 5 --k 5 --rot90
yolo classify train data=cls_dataset/B/fold_0 model=yolov8s-cls.pt imgsz=224 epochs=60 patience=15 batch=64
python scripts/demo_app.py --weights runs/classify/train/weights/best.pt --imgsz 224 --examples fotos_ejemplo
```

## Trabajo futuro

- Más imágenes por familia y de otras estaciones de muestreo.
- Clasificación jerárquica: primero el grupo (diatomea o dinoflagelado), después la familia.
- Detección con cajas (etiquetado en Roboflow) para las muestras multiclase.
- Cuantización INT8 y despliegue en STM32N6, con medición de latencia y consumo reales.

## Equipo

Roosebelt Yonatan Carmen Aguirre: CEIA, FIUBA, 2026. Docente: Esp. Ing. Gerardo Vilcamiza.

## Créditos

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL‑3.0).
- Material del curso: [vision_computadora_II](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/vision_computadora_II).
