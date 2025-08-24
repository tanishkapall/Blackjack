# Crop Yield and Resilience Prediction (India 1997–2020)

This project builds regression and classification models to predict crop yield and resilience (High/Medium/Low) using the Kaggle dataset "Agricultural Crop Yield in Indian States (1997–2020)".

## Features
- Data loading and cleaning
- EDA visualizations: rainfall, fertilizer usage, yield, crop, season, state
- Preprocessing with imputation, encoding, and scaling
- Regression (Decision Tree, Random Forest) and Classification (resilience categories)
- Train/test split and cross-validation
- Metrics and plots: RMSE, R², Accuracy, F1, confusion matrix, feature importance, predicted vs actual
- Model saving/loading with joblib
- Optional Streamlit app for quick inference

## Dataset
Download from Kaggle: `Agricultural Crop Yield in Indian States (1997–2020)`.

Place the CSV file somewhere on disk and pass its absolute path to the scripts. The code attempts to auto-detect common column names and will compute `Yield = Production / Area` if `Yield` is missing.

Expected columns (any reasonable synonyms work):
- Categorical: `State` (or `State_Name`), `Season`, `Crop`
- Numeric: `Area`, `Production`, optionally `Rainfall`, `Fertilizer`
- Temporal: `Year`/`Crop_Year` (optional)

## Quickstart

### 1) Set up environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run EDA
```bash
python scripts/run_eda.py --csv_path /absolute/path/to/dataset.csv --out_dir outputs/eda
```

### 3) Train regression model
```bash
python scripts/train_regression.py \
  --csv_path /absolute/path/to/dataset.csv \
  --model rf \
  --test_size 0.2 \
  --cv 5 \
  --out_dir outputs/regression \
  --save_path models/regressor.joblib
```

### 4) Train classification model (resilience)
```bash
python scripts/train_classification.py \
  --csv_path /absolute/path/to/dataset.csv \
  --model rf \
  --quantiles 0.33 0.66 \
  --test_size 0.2 \
  --cv 5 \
  --out_dir outputs/classification \
  --save_path models/classifier.joblib
```

### 5) Run Streamlit app
```bash
streamlit run app/streamlit_app.py -- \
  --regressor_path models/regressor.joblib \
  --classifier_path models/classifier.joblib
```

## Project Structure
```
src/
  __init__.py
  config.py
  data_loading.py
  preprocessing.py
  modeling.py
  evaluation.py
  visualization.py
scripts/
  run_eda.py
  train_regression.py
  train_classification.py
app/
  streamlit_app.py
models/
outputs/
```

## Notes
- Code is robust to missing columns and will create engineered features like fertilizer per hectare when possible.
- Modify thresholds or quantiles for resilience categories as needed.
- All scripts accept `--help` for full options.