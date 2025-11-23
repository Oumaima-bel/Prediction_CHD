import streamlit as st
import pandas as pd
from preprocessing import normalize_famhist
import joblib


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

st.title("Prédiction du risque de CHD ")
st.markdown("Renseignez les valeurs ci-dessous puis cliquez sur **Prédire**.")

FEATURES = ["sbp", "ldl", "adiposity", "famhist", "obesity", "age"]

inputs = {}

for feat in FEATURES:
    if feat == "famhist":
        inputs[feat] = st.selectbox(
            "famhist",
            options=["Absent", "Present"]
        )
    else:
        inputs[feat] = st.number_input(
            feat,
            value=0.0,
            format="%.3f",
        )

if st.button("Prédire"):
    try:
        model = load_model("Model.pkl")

        df_new = pd.DataFrame([inputs])

        df_new["famhist"] = normalize_famhist(df_new["famhist"])

        proba = model.predict_proba(df_new)[:, 1][0]
        pred = model.predict(df_new)[0]

        st.success(f"Prédiction : **{int(pred)}**")
        st.info(f"Probabilité estimée (CHD) : **{proba:.3f}**")

    except Exception as e:
        st.error(e)
