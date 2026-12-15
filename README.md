# Cuerdas · Clasificador de banjo y guitarra

Aplicación web con **Streamlit** y **ONNX Runtime** que clasifica imágenes
en `banjo` o `guitar` (guitarra).

## Origen del modelo

- **NB05:** entrenamiento de la CNN.
- **NB07:** exportación del modelo original a ONNX.
- **NB08:** aplicación y despliegue.

## Contrato de inferencia

Imagen RGB, tamaño 224 × 224, interpolación bilineal, tensor float32 de 0 a 255. La CNN aplica Rescaling 1/255 internamente.
Orden de las salidas: `banjo`, `guitar`.

## Archivos

- `app.py`: interfaz e inferencia.
- `modelo_cnn.onnx`: CNN exportada desde NB07.
- `class_names.json`: categorías y su orden.
- `model_contract.json`: contrato de entrada.
- `requirements.txt`: bibliotecas de ejecución.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue

Subir estos archivos a un repositorio GitHub y seleccionar `app.py`
como archivo principal en Streamlit Community Cloud.

El umbral del 60 % activa un aviso de incertidumbre. La red siempre elige entre las dos clases y puede equivocarse incluso con confianza alta.

La aplicación acepta PNG o JPEG de hasta 10 MB y 24 megapíxeles. Las fotos se procesan en la sesión de Streamlit. Este repositorio excluye las fotografías del dataset.
