"""Web app: upload a photograph of a potato leaf and read the answer of the service.

    streamlit run src/potato_leaf/app.py

The app has no model of its own. It sends every photograph to the service, so the log, the metrics and the
monitor see everything that is asked here. POTATO_LEAF_API is the address of the service.
"""

import pandas as pd
import streamlit as st

from potato_leaf.client import NoAnswer, ask

NAMES = {"early_blight": "Early blight", "late_blight": "Late blight", "healthy": "Healthy"}
KINDS = {"linear": "Linear layer", "svm": "SVM", "mlp": "MLP", "forest": "Random forest"}

st.set_page_config(page_title="Potato leaf classifier", layout="centered")
st.title("Potato leaf classifier")
st.write("Upload a photograph of one potato leaf, taken from above on a plain background.")

upload = st.file_uploader("Photograph", type=["jpg", "jpeg", "png", "webp"])
if upload:
    try:
        answer = ask(upload.getvalue())
    except NoAnswer as error:
        st.error(str(error))
        st.stop()
    left, right = st.columns(2)
    left.image(upload)
    shares = pd.Series({NAMES[k]: v for k, v in answer["probabilities"].items()})
    if answer["answered"]:
        right.metric("Prediction", NAMES[answer["label"]], f"{shares.max():.0%}", delta_color="off")
        right.bar_chart(shares, horizontal=True)
        place = right
    else:
        right.metric("Prediction", "No diagnosis")
        right.warning(
            "The probability of the most likely class is below the threshold of this release."
            if answer["familiar"]
            else "The novelty test rejects this image as out of distribution. The model was trained on single leaves "
            "on a uniform background and is not reliable for other images."
        )
        place = right.expander("Show prediction")
        place.bar_chart(shares, horizontal=True)
    others = pd.DataFrame(
        {
            title: {NAMES[c]: f"{p:.1%}" for c, p in answer["others"][kind].items()}
            for kind, title in KINDS.items()
            if kind in answer["others"]
        }
    )
    place.caption("Outputs of the other classifiers on the same representation. They do not affect the prediction.")
    place.table(others.T)
    st.caption(f"Model {answer['model']}")
