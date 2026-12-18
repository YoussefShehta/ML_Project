# ML_Project
A huge machine learning project including regression, classification, and clustering on City Hotel (H2) booking dataset.


## Setup

Needs Python 3.11 or newer. In PowerShell, from the project root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the app

```powershell
.venv\Scripts\python -m streamlit run app.py
```

Pick the models, fill in a booking and click **Predict** to see the
cancellation risk, the expected price per night and the customer segment.

## Rebuild the models

The app loads its models from `artifacts/`. The Random Forest price model is too large
for git, so build it once after cloning:

```powershell
$env:PYTHONPATH = "."
$env:MPLBACKEND = "Agg"   # do not open plot windows
.venv\Scripts\python -m src.tuning.regression.random_forest_tuning
```

The other price and segment models only need rebuilding when the data changes:

```powershell
.venv\Scripts\python -m src.tuning.regression.decisionTree_tuned
.venv\Scripts\python -m src.tuning.regression.knn_tuned
.venv\Scripts\python -m src.regression.LinearRegression
.venv\Scripts\python src\clustering\kmeans\kmeans_final.py
```
