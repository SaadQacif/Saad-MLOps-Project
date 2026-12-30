"""Web app: upload a photograph of a potato leaf and read the model's answer.

Run with `streamlit run src/potato_leaf/app.py`.
"""

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from potato_leaf.predict import Predictor

NAMES = {"early_blight": "Early blight", "late_blight": "Late blight", "healthy": "Healthy"}


@st.cache_resource
def load():
    return Predictor()


st.set_page_config(page_title="Potato leaf classifier", layout="centered")
st.title("Potato leaf classifier")
st.write("Upload a photograph of one potato leaf, taken from above on a plain background.")

upload = st.file_uploader("Photograph", type=["jpg", "jpeg", "png", "webp"])
if upload:
    try:
        image = Image.open(upload)
        result = load()([image])[0]
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a readable photograph.")
        st.stop()
    left, right = st.columns(2)
    left.image(image)
    shares = pd.Series({NAMES[k]: v for k, v in result.probabilities.items()})
    if result.familiar:
        right.metric("Most likely", NAMES[result.label], f"{shares.max():.0%}", delta_color="off")
        right.bar_chart(shares, horizontal=True)
    else:
        right.metric("Most likely", "No reliable answer")
        right.warning(
            "This photograph does not look like the ones the model learned from, which show one leaf on "
            "a plain sheet. On such photographs the model is often wrong."
        )
        with right.expander("Show the model's guess anyway"):
            st.bar_chart(shares, horizontal=True)
    st.caption(f"Model {result.model}")
