import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
import hashlib
from urllib.request import urlopen
from PIL import ImageOps

SHA_MOVIL = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
PESOS = "mobilenetv2-12.onnx"
ORIGEN = "https://media.githubusercontent.com/media/onnx/models/"
RUTA = "/validated/vision/classification/mobilenet/model/" + PESOS
REVISION = "c5cae0f1942c8d7727372c7b1f6b485aa39e4421"
UMBRAL = 0.02
FACTOR = 10
NOMBRES = {"banjo": "Banjo", "guitar": "Guitarra"}

def sesion(fuente):
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    return ort.InferenceSession(fuente, sess_options=config, providers=["CPUExecutionProvider"])

def obtener_verificador():
    # El ejecutable incluye el modelo fuera del directorio de los seis archivos.
    local = BASE_DIR.parent / "auxiliar" / PESOS
    if local.is_file():
        datos = local.read_bytes()
        if hashlib.sha256(datos).hexdigest() != SHA_MOVIL:
            raise ValueError("El verificador local no superó el control de integridad.")
        return sesion(datos)
    # Solo se solicitan pesos públicos. La foto no se envía a ningún servicio de reconocimiento.
    for referencia in (REVISION, "main"):
        try:
            with urlopen(ORIGEN + referencia + RUTA, timeout=18) as respuesta:
                datos = respuesta.read(14_000_000)
            if hashlib.sha256(datos).hexdigest() == SHA_MOVIL:
                return sesion(datos)
        except (OSError, ValueError):
            continue
    raise RuntimeError("No se pudo descargar o verificar MobileNetV2. Revisa tu conexión e inténtalo de nuevo.")

def evaluar_foto(imagen, cnn, movil):
    rgb = ImageOps.exif_transpose(imagen).convert("RGB")
    directa = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    x = np.asarray(directa, dtype=np.float32)
    p = cnn.run(None, {cnn.get_inputs()[0].name: x[None]})[0][0]
    if p.shape != (2,) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError("La CNN devolvió una salida inválida.")
    # Segunda vista sin deformar el instrumento ni recortar el mástil.
    ajustada = ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BILINEAR, color=(127, 127, 127))
    vistas = np.stack([x, np.asarray(ajustada, dtype=np.float32)])
    media = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    desv = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    t = ((vistas / 255 - media) / desv).transpose(0, 3, 1, 2)
    logits = movil.run(None, {movil.get_inputs()[0].name: t})[0]
    if logits.shape != (2, 1000) or not np.isfinite(logits).all():
        raise ValueError("La salida de MobileNetV2 es incompatible.")
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    q = (exps / exps.sum(axis=1, keepdims=True)).mean(axis=0)
    # ImageNet, índices desde cero. Se agrupan guitarra acústica y eléctrica.
    afines = np.array([q[420], q[402] + q[546]])
    evidencia = float(afines.sum())
    aceptada = evidencia >= UMBRAL and FACTOR * evidencia >= float(q.max())
    resultado = {"cnn": p, "evidencia": evidencia, "maximo": float(q.max()),
                 "indice": None, "combinada": None}
    if aceptada:
        mezcla = (p + afines / evidencia) / 2
        resultado.update(indice=int(mezcla.argmax()), combinada=mezcla)
    return resultado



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


@st.cache_resource(show_spinner="Preparando la CNN y el verificador…")
def cargar_modelos():
    red = sesion(str(BASE_DIR / "modelo_cnn.onnx"))
    entrada, salida = red.get_inputs()[0], red.get_outputs()[0]
    if list(entrada.shape[1:]) != [224, 224, 3] or salida.shape[-1] != 2 or entrada.type != "tensor(float)":
        raise ValueError("El modelo no coincide con el contrato del NB05.")
    return red, obtener_verificador()

def porcentaje(v):
    return f"{v:.2%}".replace(".", ",").replace("%", " %")

def main():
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
    .fuera {background:#fcf0d7;border-color:#d4ad6a;color:#63371b}
    .fuera small {color:#80562c}
    .fuera b {font-size:29px}
    .resultado p {margin:.4rem 0 0;font-size:15px;line-height:1.5;color:inherit}
    [data-testid="stExpander"] summary {color:#193c39}
    </style>
    <section class="portada">
    <small>VISIÓN ARTIFICIAL  /  NB08 · 2.0</small>
    <h1>Cuerdas</h1>
    <p>Sube una foto para identificar un banjo o una guitarra. Si la imagen no coincide, te lo indicaremos.</p>
    <svg viewBox="0 0 215 200" aria-hidden="true" fill="none" stroke="#f6d6a0" stroke-width="2">
    <g transform="rotate(17 64 119)"><circle cx="55" cy="141" r="41" fill="#2b5651"/><circle cx="55" cy="141" r="34"/><circle cx="55" cy="141" r="38" stroke-dasharray="2,8" stroke-width="3"/>
    <path d="M47 106V20L42 10V-8H68V10L63 20V106M42 148H68M51 8V163H59V8M55 8V163"/><path d="M47 44H63M47 58H63M47 72H63M47 86H63"/></g>
    <g transform="rotate(15 149 111)"><path d="M140 76Q102 76 113 110Q123 125 104 142C73 182 114 202 148 202S223 182 192 142Q173 125 183 110Q194 76 156 76Z" fill="#ba6238"/>
    <circle cx="148" cy="121" r="19" fill="#193c39"/><circle cx="148" cy="121" r="23"/>
    <path d="M140 104V12L134 3V-16H162V3L156 12V104" fill="#244a45"/>
    <path d="M140 27H156M140 42H156M140 57H156M140 72H156M140 87H156M144 10V162M148 10V162M152 10V162M126 162H170"/></g></svg>
    </section>
    """, unsafe_allow_html=True)

    try:
        class_names, contrato = cargar_metadatos()
        session, movil = cargar_modelos()
    except Exception as exc:
        st.error(f"No se pudieron preparar los modelos. {exc}")
        st.stop()

    st.markdown('<div class="paso">01  /  TU FOTOGRAFÍA</div>', unsafe_allow_html=True)
    archivo = st.file_uploader("Selecciona un archivo PNG o JPG de hasta 10 MB", type=["png","jpg","jpeg"])
    if archivo is None:
        st.caption("Prueba con el instrumento completo y bien iluminado. También puedes subir otro objeto para comprobar si la aplicación lo descarta.")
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
        vista = ImageOps.exif_transpose(imagen).convert("RGB")
        vista.thumbnail((440, 300))
        izquierda, derecha = st.columns([1, 1.15],gap="medium")
        with izquierda:
            st.image(vista, caption="Imagen seleccionada", width="content")
        with derecha:
            st.markdown('<div class="paso">02  /  IDENTIFICACIÓN</div>', unsafe_allow_html=True)
            clasificar = st.button("Clasificar", type="primary", width="stretch")
            if clasificar:
                try:
                    r = evaluar_foto(imagen, session, movil)
                except Exception:
                    st.error("No se pudo analizar la imagen. Prueba con otra fotografía.")
                    st.stop()
                if r["indice"] is None:
                    st.markdown('<div class="resultado fuera"><small>FUERA DE LAS CLASES</small><b>Instrumento no reconocido</b><p>No identifico un banjo ni una guitarra en esta imagen.</p></div>', unsafe_allow_html=True)
                    st.caption("Si aparece uno de los dos, vuelve a intentarlo con una foto más clara y el instrumento completo.")
                else:
                    indice = r["indice"]
                    nombre = NOMBRES[class_names[indice]]
                    confianza = float(r["combinada"][indice])
                    st.markdown(f'<div class="resultado"><small>INSTRUMENTO IDENTIFICADO</small><b>{nombre}</b><p>Confianza combinada · {porcentaje(confianza)}</p></div>', unsafe_allow_html=True)
                    if confianza < 0.60:
                        st.warning("La decisión es ajustada. Prueba con una foto del instrumento completo.")
        if clasificar:
            if r["indice"] is not None:
                st.markdown('<div class="paso">03  /  PUNTUACIONES POR INSTRUMENTO</div>', unsafe_allow_html=True)
                for i, c in enumerate(class_names):
                    st.progress(float(np.clip(r["combinada"][i], 0, 1)), text=f"{NOMBRES[c]} · {porcentaje(r['combinada'][i])}")
                st.caption("La puntuación combina dos modelos. No garantiza que la identificación sea correcta.")
            with st.expander("Ver detalles técnicos y probabilidades de la CNN del NB05", expanded=False):
                st.write(f"MobileNetV2 asignó {porcentaje(r['evidencia'])} en total a banjo, guitarra acústica y guitarra eléctrica.")
                if r["indice"] is None:
                    st.write("La foto no pasó el filtro. Estas dos probabilidades son solo la salida de la CNN original y se descartan para la identificación.")
                else:
                    st.write("La foto pasó el filtro. La decisión final combina la CNN original con el verificador.")
                tabla = pd.DataFrame({"Clase": [NOMBRES[c] for c in class_names], "CNN original": r["cnn"]})
                st.dataframe(tabla, hide_index=True, width="stretch",
                             column_config={"CNN original": st.column_config.NumberColumn(format="percent")})
                st.bar_chart(tabla.set_index("Clase")["CNN original"], color="#277465", height=175)
    with st.expander("Cómo funciona la clasificación"):
        st.write("La CNN del NB05 aprendió a distinguir banjos y guitarras. MobileNetV2, entrenado en ImageNet, comprueba si hay suficiente evidencia de esos instrumentos. Si la foto pasa el filtro, cada modelo aporta la mitad de la puntuación final.")
        st.write("El filtro exige que las tres categorías de interés sumen al menos el 2 % y alcancen al menos una décima parte del valor de la categoría más probable. Puede rechazar instrumentos reales o confundir otros objetos.")
        st.caption("La versión web procesa la foto en Streamlit. El ejecutable de escritorio la procesa en tu equipo. El verificador no envía la imagen a un servicio externo.")

if __name__ == "__main__":
    main()
