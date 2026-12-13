import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from huggingface_hub import hf_hub_download
from tensorflow import keras

REPO_ID = "nattly/bean-leaf-mobilenetv2"   
CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]
NICE = {"angular_leaf_spot": "Angular leaf spot",
        "bean_rust": "Bean rust",
        "healthy": "Healthy"}
ADVICE = {
    "angular_leaf_spot": "Angular leaf spot is a fungal disease. Remove badly affected leaves "
                         "and ask your agricultural extension officer which treatment to use.",
    "bean_rust": "Bean rust is a fungal disease with rust-coloured spots. Ask your agricultural "
                 "extension officer which treatment to use and avoid working in wet fields.",
    "healthy": "The leaf looks healthy. Keep checking your plants regularly.",
}
LOW_CONFIDENCE = 0.70
IMG_SIZE = 224

st.set_page_config(page_title="Bean Leaf Doctor", page_icon="🌱", layout="centered")


@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id=REPO_ID, filename="mobilenet_finetuned.keras")
    return keras.models.load_model(path)


st.title("🌱 Bean Leaf Doctor")
st.write("Take or upload a clear photo of **one bean leaf** to check for "
         "angular leaf spot or bean rust.")
st.info("This app only knows bean leaves. It cannot tell if a photo is not a bean leaf "
        "(for example a flower, another plant or an object). If your photo is not a single "
        "bean leaf, please ignore the result.")

source = st.radio("Photo source", ["Upload a photo", "Use camera"], horizontal=True)
file = (st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png"])
        if source == "Upload a photo" else st.camera_input("Take a photo of a leaf"))

if file is not None:
    try:
        image = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("We could not read this file. Please upload a JPG or PNG photo.")
        st.stop()

    if min(image.size) < 64:
        st.error("This photo is too small. Please use a clearer, larger photo.")
        st.stop()

    st.image(image, caption="Your photo", use_container_width=True)

    with st.spinner("Checking the leaf..."):
        model = load_model()
        x = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")[None]
        probs = model.predict(x, verbose=0)[0]

    order = np.argsort(probs)[::-1]
    top, second = CLASS_NAMES[order[0]], CLASS_NAMES[order[1]]
    confidence = float(probs[order[0]])

    if confidence < LOW_CONFIDENCE:
        st.warning(
            f"We are not sure. The closest match is **{NICE[top]}** ({confidence:.0%}), "
            "but this may not be a clear bean leaf. Please take a closer photo in good "
            "light, or ask an extension officer.")
    else:
        if top == "healthy":
            st.success(f"If this is a bean leaf: **{NICE[top]}** ({confidence:.0%} sure)")
        else:
            st.error(f"If this is a bean leaf: **{NICE[top]}** ({confidence:.0%} sure)")
        st.write(ADVICE[top])
        st.caption(f"Second most likely: {NICE[second]} ({float(probs[order[1]]):.0%})")

    st.caption("This app gives guidance only and can make mistakes. Please confirm with an "
               "agricultural extension officer before treating your crop.")
