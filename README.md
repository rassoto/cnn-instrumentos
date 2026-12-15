# Cuerdas · CNN propia de banjo y guitarra

[Usar la aplicación](https://cuerdas-ml2026.streamlit.app/) · NB08 · Versión 3.0

Carga una foto PNG o JPG de hasta 10 MB y 24 megapíxeles. Pulsa **Clasificar**. Si aparecen varios instrumentos, prueba con una foto que muestre solo uno.

| Respuesta | Qué significa |
|---|---|
| Banjo o Guitarra | La foto pasó el filtro y la CNN eligió la clase de mayor probabilidad. |
| Instrumento no reconocido | La imagen se aleja del patrón de referencia. Puede ser un objeto ajeno o una foto difícil de un instrumento válido. |
| Archivo inválido | El contenido no se pudo leer como una foto compatible. |

## Una sola CNN

Se utiliza el modelo del NB05 recuperado en la evaluación y exportado en el NB07. El ONNX y el orden de las clases permanecen sin cambios. No hay servicios de reconocimiento externos ni descarga de pesos. El servidor de Streamlit procesa las imágenes que se suben a la web. El ejecutable de escritorio las procesa localmente.

La CNN recibe RGB de 224 × 224 en float32 con valores entre 0 y 255 y aplica su propia normalización. Devuelve dos probabilidades en el orden `banjo`, `guitar`. La advertencia por debajo del 60 % indica que hay poca diferencia entre las opciones.

## Cómo funciona el rechazo

Una copia en memoria de la misma red permite leer los 32 mapas de su primera capa MaxPool. Se comparan la variación y la orientación de los bordes con estadísticas de las 228 fotos de entrenamiento mediante dos distancias de Mahalanobis regularizadas. Para cada distancia se usa como límite el percentil 96 de las 76 fotos de validación. Si alguna distancia supera su límite, la aplicación se abstiene. No se asigna una probabilidad a una tercera clase.

## Evaluación

En las 77 fotos de prueba con el lector Pillow, la CNN sola acertó 50 (64,94 %). Con el rechazo hubo 44 aciertos, 26 confusiones y 7 rechazos de instrumentos reales (57,14 % de aciertos sobre el total). Los 77 archivos contienen instrumentos conocidos. Las pruebas con objetos ajenos se documentan por separado en el NB08. Una foto ajena puede superar el filtro.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

En Streamlit Community Cloud se usa la rama `main` y el archivo `app.py`. El proyecto tiene seis archivos. El código de la interfaz está en `app.py`, la CNN en `modelo_cnn.onnx`, las etiquetas en `class_names.json`, la configuración y estadísticas agregadas en `model_contract.json`, las dependencias en `requirements.txt` y la documentación en `README.md`. El repositorio no incluye las fotos del conjunto privado.
