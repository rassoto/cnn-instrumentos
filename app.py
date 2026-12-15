import json
import hashlib
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

NOMBRES = ["Banjo", "Guitarra"]
RECHAZO = "Instrumento no reconocido"

def abrir_cnn(ruta):
    # Una sola red. La copia en memoria expone el primer MaxPool para medir sus activaciones.
    grafo = onnx.load(str(ruta))
    pools = [n for n in grafo.graph.node if n.op_type == "MaxPool"]
    if len(pools) != 3 or len(grafo.graph.output) != 1:
        raise ValueError("Arquitectura distinta de la CNN del NB07.")
    capa = pools[0].output[0]
    extra = onnx.helper.make_tensor_value_info(capa, onnx.TensorProto.FLOAT, [None, 32, 112, 112])
    grafo.graph.output.append(extra)
    onnx.checker.check_model(grafo)
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    red = ort.InferenceSession(grafo.SerializeToString(), sess_options=config,
                               providers=["CPUExecutionProvider"])
    entrada = red.get_inputs()[0]
    if list(entrada.shape[1:]) != [224, 224, 3] or red.get_outputs()[0].shape[-1] != 2:
        raise ValueError("La forma de entrada o de salida no coincide con el NB07.")
    return red

def describir(foto, red):
    # Exactamente la vista usada por la CNN del NB07.
    rgb = foto.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32)[None]
    p, mapas = red.run(None, {red.get_inputs()[0].name: x})
    p = p[0]
    if not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError("Probabilidades inválidas.")
    a = mapas[0]
    dx = np.diff(a, axis=2)
    dy = np.diff(a, axis=1)
    variacion = (np.abs(dx).mean((1,2)) + np.abs(dy).mean((1,2))) / 2
    dx, dy = dx[:, :-1, :], dy[:, :, :-1]
    xx = (dx*dx).mean((1,2))
    yy = (dy*dy).mean((1,2))
    xy = (dx*dy).mean((1,2))
    orientacion = np.hypot(xx-yy, 2*xy) / (xx+yy+1e-8)
    return p, np.stack([variacion, orientacion]).astype(np.float64)

def distancia(x, perfil):
    z = (x - np.asarray(perfil["media"])) / np.asarray(perfil["escala"])
    d2 = np.einsum("...i,ij,...j->...", z, np.asarray(perfil["precision"]), z)
    return np.sqrt(np.maximum(d2, 0))

def ajustar_perfiles(entrenamiento, validacion):
    # No se utilizan etiquetas de prueba ni fotografías externas para calcular estos valores.
    perfiles = []
    for i in range(2):
        x = entrenamiento[:, i, :]
        media = x.mean(axis=0)
        escala = np.maximum(x.std(axis=0), 1e-6)
        z = (x - media) / escala
        cov = z.T @ z / len(z)
        precision = np.linalg.inv(cov + 0.10 * np.eye(cov.shape[0]))
        perfil = dict(media=media.tolist(), escala=escala.tolist(), precision=precision.tolist())
        perfil["limite"] = float(np.quantile(distancia(validacion[:, i, :], perfil), 0.96))
        perfiles.append(perfil)
    return perfiles

def decidir(p, rasgos, perfiles):
    razones = np.array([distancia(rasgos[i], perfil) / perfil["limite"]
                        for i, perfil in enumerate(perfiles)])
    if razones.shape != (2,) or not np.isfinite(razones).all():
        raise ValueError("No se pudo validar la entrada.")
    indice = int(np.argmax(p)) if max(razones) <= 1.0 else None
    return dict(indice=indice, clase=RECHAZO if indice is None else NOMBRES[indice],
                probabilidades=p, razones=razones)

def predecir_foto(foto, red, perfiles):
    p, rasgos = describir(foto, red)
    return decidir(p, rasgos, perfiles)



import pandas as pd
import streamlit as st
BASE_DIR = Path(__file__).resolve().parent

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


@st.cache_resource(show_spinner="Cargando la CNN del proyecto…")
def cargar_recursos():
    _, contrato = cargar_metadatos()
    ruta = BASE_DIR / "modelo_cnn.onnx"
    perfil = contrato["rechazo"]
    if hashlib.sha256(ruta.read_bytes()).hexdigest() != perfil["sha256"]:
        raise ValueError("El perfil de referencia corresponde a otra versión del modelo.")
    if len(perfil["perfiles"]) != 2:
        raise ValueError("Faltan los perfiles del entrenamiento.")
    return abrir_cnn(ruta), perfil["perfiles"]

def mostrar_probabilidades(r):
    tabla = pd.DataFrame({"Instrumento": NOMBRES, "Probabilidad": r["probabilidades"]})
    st.dataframe(tabla, hide_index=True, width="stretch",
                 column_config={"Probabilidad":st.column_config.NumberColumn(format="percent")})
    st.bar_chart(tabla.set_index("Instrumento")["Probabilidad"], color="#277465", height=175)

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
    <small>VISIÓN ARTIFICIAL  /  NB08 · 3.0</small>
    <h1>Cuerdas</h1>
    <p>¿Banjo o guitarra? Sube una foto para identificar el instrumento con la CNN del proyecto.</p>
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
        red, perfiles = cargar_recursos()
    except Exception as exc:
        st.error(f"No se pudo cargar la CNN. {exc}")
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
        vista = imagen.convert("RGB")
        vista.thumbnail((440, 300))
        izquierda, derecha = st.columns([1, 1.15],gap="medium")
        with izquierda:
            st.image(vista, caption="Imagen seleccionada", width="content")
        with derecha:
            st.markdown('<div class="paso">02  /  IDENTIFICACIÓN</div>', unsafe_allow_html=True)
            clasificar = st.button("Clasificar", type="primary", width="stretch")
            if clasificar:
                try:
                    r = predecir_foto(imagen, red, perfiles)
                except Exception:
                    st.error("No se pudo analizar la foto. Prueba con otra imagen PNG o JPG.")
                    st.stop()
                if r["indice"] is None:
                    st.markdown('<div class="resultado fuera"><small>FUERA DEL PATRÓN APRENDIDO</small><b>Instrumento no reconocido</b><p>No puedo identificar un banjo ni una guitarra en esta imagen.</p></div>', unsafe_allow_html=True)
                    st.caption("Si aparece uno de los dos, prueba con otra foto donde se vea completo y con buena luz.")
                else:
                    confianza = float(r["probabilidades"][r["indice"]])
                    st.markdown(f'<div class="resultado"><small>PREDICCIÓN DE LA CNN</small><b>{r["clase"]}</b><p>Confianza · {porcentaje(confianza)}</p></div>', unsafe_allow_html=True)
                    if confianza < 0.60:
                        st.warning("Confianza inferior al 60 %. Prueba con otra foto del instrumento completo.")
        if clasificar:
            if r["indice"] is not None:
                st.markdown('<div class="paso">03  /  PROBABILIDADES DE LA CNN</div>', unsafe_allow_html=True)
                mostrar_probabilidades(r)
            with st.expander("Cómo se tomó esta decisión"):
                st.write("El filtro compara dos características de la imagen con las fotos de entrenamiento. Un valor superior a 1 en cualquiera de ellas activa el rechazo.")
                v, o = r["razones"]
                st.write(f"Variación de los bordes · {v:.3f}   /   Orientación · {o:.3f}".replace(".", ","))
                if r["indice"] is None:
                    st.write("La salida binaria queda descartada. Las probabilidades siguientes solo muestran lo que calculó la CNN antes del filtro.")
                    mostrar_probabilidades(r)
                st.caption("El filtro puede descartar un instrumento real o aceptar un objeto ajeno. La confianza solo compara dos clases.")
    with st.expander("Acerca del modelo"):
        st.write("Cuerdas utiliza únicamente la CNN de banjo y guitarra del NB05 exportada a ONNX en el NB07. La red procesa imágenes RGB de 224 × 224 píxeles y las normaliza internamente.")
        st.write("La respuesta «Instrumento no reconocido» se basa en la primera capa de agrupación de la misma red. Las imágenes aceptadas muestran la clase de mayor probabilidad, sin alterar las puntuaciones de la CNN.")
        st.caption("La aplicación web procesa cada foto en Streamlit. El ejecutable de escritorio la procesa en tu equipo.")

if __name__ == "__main__":
    main()
