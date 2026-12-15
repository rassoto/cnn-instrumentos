# Cuerdas · Banjo y guitarra

[Probar en Streamlit](https://cuerdas-ml2026.streamlit.app/) · Machine Learning 2026 · NB08 · v2.0

Carga una foto PNG o JPEG de hasta 10 MB y 24 megapíxeles y pulsa **Clasificar**. El resultado puede ser **Banjo**, **Guitarra** o **Instrumento no reconocido**. El panel de detalles separa las probabilidades de la CNN original de la decisión de la aplicación.

## Cómo decide

1. La CNN entrenada en el NB05 con el dataset propio y exportada en el NB07 sigue intacta. Recibe RGB de 224 × 224 en float32 con valores de 0 a 255. Normaliza internamente y devuelve dos probabilidades en el orden `banjo`, `guitar`.
2. [MobileNetV2 del catálogo ONNX](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) evalúa la imagen redimensionada y otra vista que conserva sus proporciones. Se promedian sus salidas softmax. Se suman las [categorías de ImageNet](https://github.com/pytorch/hub/blob/master/imagenet_classes.txt) de banjo (420), guitarra acústica (402) y guitarra eléctrica (546), con índices desde cero.
3. Si esa suma es menor al 2 % o a la décima parte del valor máximo de las 1000 categorías, se descarta la clasificación binaria. Es una regla de rechazo, no una tercera clase entrenada.
4. Para las fotos aceptadas se agrupan las guitarras, se normalizan las dos puntuaciones y se promedian en partes iguales con la CNN. Si la puntuación ganadora es menor al 60 %, se recomienda otra foto. La confianza combinada no está calibrada como probabilidad de acierto.

## Resultados y límites

En las mismas 77 imágenes reservadas del NB05, con Pillow, la CNN sola acertó 50. La versión 2 acertó 66, confundió 3 y rechazó 8 instrumentos reales. Los rechazos de instrumentos cuentan como errores. La evaluación del conjunto propio no estima la tasa de rechazo de objetos desconocidos. Los fondos complejos, los encuadres parciales y otros instrumentos de cuerda pueden causar errores.

## Ejecución

```bash
pip install -r requirements.txt
streamlit run app.py
```

La versión web descarga al iniciar los [pesos de MobileNetV2](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx) y comprueba su SHA-256 antes de usarlos. La descarga solo solicita los pesos. Streamlit procesa la fotografía en el servidor de la aplicación. La versión de escritorio incluye los pesos en una carpeta auxiliar para funcionar sin conexión.

## Archivos del proyecto

- `app.py` contiene la interfaz y la lógica de decisión.
- `modelo_cnn.onnx` contiene la CNN del proyecto.
- `class_names.json` y `model_contract.json` registran sus clases y preprocesamiento.
- `requirements.txt` declara las dependencias.
- `README.md` explica cómo usar y evaluar el sistema.

En Streamlit Community Cloud se usa la rama `main` y el archivo `app.py`. Las fotos del dataset no se publican en este repositorio.

