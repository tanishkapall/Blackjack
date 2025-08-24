from __future__ import annotations

import argparse
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import DATASET_CONFIG


def build_input_form():
    st.sidebar.header("Inputs")

    state = st.sidebar.text_input("State", "Karnataka")
    season = st.sidebar.text_input("Season", "Kharif")
    crop = st.sidebar.text_input("Crop", "Rice")

    area = st.sidebar.number_input("Area (hectares)", min_value=0.0, value=1000.0, step=10.0)
    production = st.sidebar.number_input("Production (tonnes)", min_value=0.0, value=3000.0, step=10.0)
    rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, value=800.0, step=1.0)
    fertilizer = st.sidebar.number_input("Fertilizer (kg)", min_value=0.0, value=50000.0, step=10.0)
    year = st.sidebar.number_input("Year", min_value=1990, max_value=2100, value=2015, step=1)

    data = {
        DATASET_CONFIG.state_col: state,
        DATASET_CONFIG.season_col: season,
        DATASET_CONFIG.crop_col: crop,
        DATASET_CONFIG.area_col: area,
        DATASET_CONFIG.production_col: production,
        DATASET_CONFIG.rainfall_col: rainfall,
        DATASET_CONFIG.fertilizer_col: fertilizer,
        DATASET_CONFIG.year_col: year,
    }

    df = pd.DataFrame([data])
    # Compute yield if not provided
    if DATASET_CONFIG.yield_col not in df.columns:
        df[DATASET_CONFIG.yield_col] = np.where(
            df[DATASET_CONFIG.area_col] > 0, df[DATASET_CONFIG.production_col] / df[DATASET_CONFIG.area_col], np.nan
        )
    return df


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--regressor_path", default="models/regressor.joblib")
    parser.add_argument("--classifier_path", default="models/classifier.joblib")
    args, _ = parser.parse_known_args()

    st.title("Crop Yield and Resilience Predictor")

    # Load models if available
    regressor = None
    classifier = None
    try:
        regressor = joblib.load(args.regressor_path)
    except Exception:
        st.warning("Regressor model not found. Train and provide --regressor_path.")
    try:
        classifier = joblib.load(args.classifier_path)
    except Exception:
        st.warning("Classifier model not found. Train and provide --classifier_path.")

    input_df = build_input_form()

    st.subheader("Current Input")
    st.dataframe(input_df)

    if st.button("Predict"):
        X = input_df.drop(columns=[DATASET_CONFIG.yield_col], errors="ignore")

        if regressor is not None:
            try:
                y_pred = regressor.predict(X)
                st.success(f"Predicted Yield: {float(y_pred[0]):.4f} (tonnes per hectare)")
            except Exception as e:
                st.error(f"Regression prediction failed: {e}")

        if classifier is not None:
            try:
                y_cls = classifier.predict(X)
                st.info(f"Resilience Category: {str(y_cls[0])}")
            except Exception as e:
                st.error(f"Classification prediction failed: {e}")


if __name__ == "__main__":
    main()