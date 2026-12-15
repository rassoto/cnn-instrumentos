import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
NOMBRES = {"banjo": "Banjo", "guitar": "Guitarra"}
st.set_page_config(page_title="Cuerdas · Banjo y guitarra", page_icon="🎸", layout="centered")
st.markdown("""
<style>
.stApp {background:#fbf8f1;color:#252b2a}
header[data-testid="stHeader"] {background:transparent}
.block-container {max-width:840px;padding-top:3.4rem;padding-bottom:3rem}
.portada {background:#193c39;border-radius:20px;padding:28px 30px;position:relative;overflow:hidden;color:#fff9eb}
.portada h1 {font:normal 54px/1.05 Georgia,serif;letter-spacing:-2px;color:#fff9eb;padding:9px 0}
.portada p {max-width:68%;font:16px/1.45 system-ui;margin:0;color:#e6f0e9}
.portada small,.paso {letter-spacing:2px;font:700 11px/1.35 system-ui;letter-spacing:2px}
.portada small {color:#f4c58a}
.portada svg {position:absolute;right:1%;bottom:-20px;width:32%;height:118%}
.paso {color:#8b472d;margin:10px 0 2px}
div[data-testid="stFileUploaderDropzone"],section[data-testid="stFileUploaderDropzone"] {background:#f0ebe1;border:1.5px dashed #ac9e87;border-radius:14px}
div[data-testid="stFileUploader"] p,div[data-testid="stFileUploader"] small,div[data-testid="stFileUploader"] span {color:#243733}
div[data-testid="stFileUploader"] button {color:#193c39;background:white;border-color:#b7b7a9}
button[kind="primary"] {background:#994329;color:white;border:none;border-radius:11px;font-weight:650}
button[kind="primary"]:hover {background:#71321f}
[data-testid="stImage"] img {border-radius:12px}
[data-testid="stCaptionContainer"] p {color:#4d605a}
.resultado {padding:17px 20px;border:1px solid #cad8cc;border-radius:15px;background:#e8f0e8;color:#163b34}
.resultado b {font:normal 34px/1.3 Georgia,serif}
.resultado small {display:block;font:600 12px system-ui;letter-spacing:1px;color:#385c53}
.stApp h2,.stApp h3 {color:#193c39}
@media(max-width:550px){.portada{padding:22px}.portada h1{font-size:41px}.portada p{max-width:78%;font-size:14px}.portada svg{right:-5%;width:31%}.portada small{font-size:9px;letter-spacing:1px}}
</style>
<section class="portada">
<small>VISIÓN ARTIFICIAL  /  NB08</small>
<h1>Cuerdas</h1>
<p>¿Banjo o guitarra? Prueba con una foto y compara las dos probabilidades.</p>
<svg viewBox="0 0 215 200" aria-hidden="true" fill="none" stroke="#f6d6a0" stroke-width="2">
<g transform="rotate(17 64 119)"><circle cx="55" cy="141" r="41" fill="#2b5651"/><circle cx="55" cy="141" r="34"/><circle cx="55" cy="141" r="38" stroke-dasharray="2,8" stroke-width="3"/>
<path d="M47 106V20L42 10V-8H68V10L63 20V106M42 148H68M51 8V163H59V8M55 8V163"/><path d="M47 44H63M47 58H63M47 72H63M47 86H63"/></g>
<g transform="rotate(15 149 111)"><path d="M140 76Q102 76 113 110Q123 125 104 142C73 182 114 202 148 202S223 182 192 142Q173 125 183 110Q194 76 156 76Z" fill="#ba6238"/>
<circle cx="148" cy="121" r="19" fill="#193c39"/><circle cx="148" cy="121" r="23"/>
<path d="M140 104V12L134 3V-16H162V3L156 12V104" fill="#244a45"/>
<path d="M140 27H156M140 42H156M140 57H156M140 72H156M140 87H156M144 10V162M148 10V162M152 10V162M126 162H170"/></g></svg>
</section>
""", unsafe_allow_html=True)

@st.cache_resource
def cargar_modelo():
    return ort.InferenceSession(str(BASE_DIR / "modelo_cnn.onnx"), providers=["CPUExecutionProvider"])

@st.cache_data
def cargar_metadatos():
    clases = json.loads((BASE_DIR / "class_names.json").read_text(encoding="utf-8"))
    contrato = json.loads((BASE_DIR / "model_contract.json").read_text(encoding="utf-8"))
    if clases != ["banjo", "guitar"] or contrato["clases"] != clases:
        raise ValueError("El orden de clases es incompatible con el NB05.")
    if (contrato["input_shape"] != [1, 224, 224, 3] or contrato["canales"] != "RGB"
        or contrato["tipo_entrada"] != "float32" or contrato["rango_pixeles"] != [0, 255]
        or contrato["normalizacion_interna"] is not True):
        raise ValueError("Revisa el tamaño, el tipo y la escala de entrada.")
    return clases, contrato

try:
    session = cargar_modelo()
    class_names, contrato = cargar_metadatos()
    entrada_info, salida_info = session.get_inputs()[0], session.get_outputs()[0]
    if list(entrada_info.shape[1:]) != [224, 224, 3] or salida_info.shape[-1] != 2 or entrada_info.type != "tensor(float)":
        raise ValueError("El modelo no coincide con el contrato del NB05.")
except Exception as exc:
    st.error(f"No se pudo cargar el modelo. {exc}")
    st.stop()

def predecir(imagen):
    imagen = imagen.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    x = np.asarray(imagen, dtype=np.float32)[None, ...]
    probs = session.run([salida_info.name], {entrada_info.name: x})[0][0]
    if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1, atol=1e-5):
        raise ValueError("Probabilidades inválidas.")
    indice = int(np.argmax(probs))
    return indice, float(probs[indice]), probs

st.markdown('<div class="paso">01  /  TU FOTOGRAFÍA</div>', unsafe_allow_html=True)
archivo = st.file_uploader("Selecciona un archivo PNG o JPG de hasta 10 MB", type=["png","jpg","jpeg"])
if archivo is None:
    st.caption("Para probar el modelo, elige una foto donde se vea la caja del instrumento y el mástil. Si subes otro objeto, igualmente elegirá una de las dos clases.")
else:
    try:
        if archivo.size > 10 * 1024 * 1024:
            st.error("El archivo supera los 10 MB. Usa una foto más pequeña.")
            st.stop()
        imagen = Image.open(archivo)
        if imagen.format not in ("PNG","JPEG") or imagen.width * imagen.height > 24000000:
            st.error("Usa una imagen PNG o JPG de hasta 24 megapíxeles.")
            st.stop()
        imagen.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("El archivo no es una imagen válida.")
        st.stop()
    vista = imagen.convert("RGB")
    vista.thumbnail((440, 300))
    izquierda, derecha = st.columns([1, 1.15],gap="medium")
    with izquierda:
        st.image(vista, caption="Imagen seleccionada", width="content")
    with derecha:
        st.markdown('<div class="paso">02  /  IDENTIFICACIÓN</div>', unsafe_allow_html=True)
        clasificar = st.button("Clasificar", type="primary", width="stretch")
        if clasificar:
            indice, confianza, probabilidades = predecir(imagen)
            nombre = NOMBRES[class_names[indice]]
            st.markdown(f'<div class="resultado"><small>CLASE PREDICHA</small><b>{nombre}</b><br>Confianza · {confianza:.2%}</div>', unsafe_allow_html=True)
            if confianza < 0.60:
                st.warning("Confianza inferior al 60 %. Prueba otra foto con el instrumento completo.")
    if clasificar:
        st.markdown('<div class="paso">03  /  PROBABILIDADES POR CLASE</div>', unsafe_allow_html=True)
        tabla = pd.DataFrame({"Clase": [NOMBRES[c] for c in class_names], "Probabilidad": probabilidades})
        st.dataframe(tabla.sort_values("Probabilidad", ascending=False), hide_index=True, width="stretch",
                     column_config={"Probabilidad":st.column_config.NumberColumn(format="percent")})
        st.bar_chart(tabla.set_index("Clase")["Probabilidad"],color="#277465",height=200)
        st.caption("La confianza expresa cómo reparte el modelo la probabilidad entre sus dos opciones. Puede equivocarse incluso con confianza alta.")
with st.expander("Cómo funciona la clasificación"):
    st.write("La CNN del NB05 se entrenó con imágenes de banjos y guitarras. ONNX Runtime calcula las probabilidades en CPU. Cada foto se convierte a RGB y se redimensiona a 224 × 224. El propio modelo normaliza los píxeles.")
    st.caption("La versión web procesa la foto en Streamlit. Para mantener la foto en tu equipo, usa la aplicación de escritorio.")

