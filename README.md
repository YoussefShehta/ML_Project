# Team 31_ML-Project

Regression, classification and clustering on the City Hotel (H2) booking dataset.

- GitHub repository: https://github.com/YoussefShehta/ML_Project
- Submitted commit SHA: [paste here]

## Setup

Needs Python 3.11 or newer. Run everything from the main project folder.

Mac / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=".:src/clustering"
export MPLBACKEND=Agg
```

On a Mac, XGBoost may also need: brew install libomp

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = ".;src/clustering"
$env:MPLBACKEND = "Agg"
```

## Build the models

The trained models are not in the ZIP. These commands save them in artifacts/.
The tuning commands can take several minutes each.

```
python -m src.regression.LinearRegression
python -m src.tuning.regression.decisionTree_tuned
python -m src.tuning.regression.knn_tuned
python -m src.tuning.regression.random_forest_tuning

python -m src.tuning.classification.tuned_Logistic_Regression
python -m src.tuning.classification.tuned_Random_Forest
python -m src.tuning.classification.tuned_XGBoost
python -m src.tuning.classification.XGBoost_PCA
python -m src.tuning.classification.XGBoost_LDA

python -m kmeans.kmeans_final
```

## Run the app

```
streamlit run app.py
```

## K-Means prediction in the terminal

```
python -m kmeans.predict
python -m kmeans.tree_reference
```

The plots are saved in src/clustering/kmeans/results/final.
