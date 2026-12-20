# AUTOVALUE Web Portal

## Step 1 — Export your trained model from Colab

After the cell that creates `best_model`, run this new cell:

```python
import joblib
from google.colab import files

bundle = {
    "model": best_model,
    "brands": sorted(data["company"].dropna().unique().tolist()),
    "fuels": sorted(data["fuel_type"].dropna().unique().tolist())
}
joblib.dump(bundle, "car_price_model.joblib")
files.download("car_price_model.joblib")
```

## Step 2 — Project files

Keep these three files together:
- `app.py` (included)
- `requirements.txt` (included)
- `car_price_model.joblib` (downloaded from your Colab)

## Step 3 — Run on your computer

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Step 4 — Publish online

Upload all three files to a GitHub repository. Then create an app in Streamlit Community Cloud, select that repository and `app.py`, and deploy.

The app expects the notebook's feature columns in this exact order: `name`, `company`, `year`, `kms`, `fuel_type`.
