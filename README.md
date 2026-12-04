# Team 12 — Temporal drift in hourly bike-sharing demand

MSc Machine Learning group project (KBTU). Members: Myrzakhanov Zhanibek (26MD0627), Rakhmankul Bekzhan (26MD0339).

**Research question.** Does a model trained on 2011 data lose accuracy when it predicts 2012 demand, and how many months of 2012 data must be added to the training set to recover most of the lost accuracy?

**Data.** UCI Bike Sharing Dataset, `hour.csv` (Capital Bikeshare, Washington D.C., 2011–2012, 17,379 hours, CC BY 4.0).
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit app: user input → predicted bikes per hour → SHAP waterfall explanation |
| `team12_features.py` | Feature engineering functions and the scikit-learn pipeline (same as Weeks 2–3) |
| `team12_plots.py` | SHAP waterfall plot used by the app and the notebook |
| `team12_best_pipeline.joblib` | Fitted pipeline (preprocessing + tuned XGBoost), trained on the 80% training split |
| `Team12_Week4_Analysis.ipynb` | Final model table, ablation study, error analysis, SHAP, drift experiment |
| `figures/` | Figures and CSV tables used in the report and slides |
| `Team12_demo_backup.html` | Static backup of the demo (three test-set hours) |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. On https://share.streamlit.io choose **Create app → Deploy a public app from GitHub**, pick the repository, branch `main`, main file `app.py`.
3. In **Advanced settings** choose Python **3.13**, then **Deploy**.

If the saved `.joblib` file cannot be loaded on the server (library version mismatch), the app retrains the same pipeline from `hour.csv` on start-up (about 20 seconds) and says so in the "What the model receives" section.

Reproducibility: `random_state = 42`, Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1.
