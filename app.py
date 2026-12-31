"""Web app:  streamlit run app.py"""
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from leafcg.heat import overlay
from leafcg.predictor import Predictor

LEVELS = {"0": "Healthy (0%)", "1": "Slight (up to 10%)",
          "2": "Medium (10-40%)", "3": "Serious (over 40%)"}

st.set_page_config(page_title="Plant disease and severity", layout="wide")


@st.cache_resource
def load():
    return Predictor()


st.title("Plant disease classification and severity grading")
try:
    predictor = load()
except FileNotFoundError as exc:
    st.error(f"{exc} See README.md.")
    st.stop()

upload = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
if upload:
    image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    result = predictor.predict(image)
    st.image(image, width=320)
    for column, (task, r) in zip(st.columns(3), result.items()):
        label = LEVELS.get(str(r["label"]), r["label"]) if task == "level" else r["label"]
        title = "Severity" if task == "level" else task.title()
        column.metric(title, str(label))
        column.caption(f"Similarity {r['similarity']:.3f} (not a probability)")
        if r["unknown"]:
            column.warning("Low similarity: may be a category not in the library.")
        column.image(overlay(np.array(image), r["heatmap"]), caption="Regions that matched")
        column.image(r["match"], caption="Most similar library image")
    st.info("Confirm the diagnosis with an agriculture expert before using any pesticide.")
