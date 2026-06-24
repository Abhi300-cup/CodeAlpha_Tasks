# Credit Score Classification — Streamlit App

A web app version of the EDA & Modeling notebook built for the CodeAlpha certification project.
Predicts a customer's **Credit Score** (`Good` / `Standard` / `Poor`) from their banking profile.

## Setup

1. Make sure `train.csv` is in the same folder as `app.py` (already included here).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. It will open automatically in your browser at `http://localhost:8501`.

## Pages

- **🏠 Overview** — dataset summary and key metrics
- **🧹 Data Cleaning** — before/after view of the raw data corruption and how it was fixed
- **📊 EDA** — interactive charts: demographics, financial behavior, categorical factors, correlations
- **🤖 Model Performance** — accuracy comparison, classification report, confusion matrix, feature importance
- **🔮 Predict** — enter a customer's details and get a live credit score prediction with class probabilities

## Notes

- The first load takes ~10–20 seconds while the data is cleaned and the Random Forest model is trained;
  this is cached afterward so subsequent interactions are instant.
- Model: Random Forest Classifier (~80% test accuracy), chosen over Logistic Regression after comparison
  in the **Model Performance** page.
