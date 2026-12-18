# Telecom Customer Churn — Data Mining Project

End-to-end data mining project on the **IBM Telco Customer Churn** dataset (`7,043` raw records -> `7,021` cleaned records, `20` features), covering:
- **Outlier Detection:** Standard Deviation, IQR, Z-Score, and Mahalanobis Distance
- **Classification:** Logistic Regression, KNN, Decision Tree, and Random Forest (5-fold Stratified GridSearchCV)
- **Clustering:** K-Means and Hierarchical Clustering (Ward linkage)
- **Association Rules:** Apriori (`support`, `confidence`, `lift`)
- **Interactive GUI:** Built with Streamlit (`app.py`)

**Live app:** https://omar-telecom-churn-mining.streamlit.app

## Dataset
- Included locally as `Telco-Customer-Churn.csv` (raw) and `telco_clean.csv` (cleaned).
- Public IBM source URL: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Folder contents
| File | What it is |
|---|---|
| `Telecom_Churn_Data_Mining_Report.pdf` | Report (Section 1 problem, 2 steps, 3 source code, 4 visualizations & tables) |
| `Telecom_Churn_Data_Mining.ipynb` | Full notebook with all code and outputs |
| `app.py` | Streamlit GUI |
| `Telco-Customer-Churn.csv` / `telco_clean.csv` | Raw and cleaned data |
| `model_metrics.csv`, `churn_model.joblib` | Test metrics table and the saved best model (Random Forest) |
| `figures/` | All figures used in the report |

## Key results (held-out test set, 1,405 customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.782 | 0.613 | 0.840 |
| KNN | 0.796 | 0.632 | 0.546 | 0.586 | 0.830 |
| Decision Tree | 0.738 | 0.503 | 0.788 | 0.614 | 0.829 |
| **Random Forest** | 0.755 | 0.525 | 0.788 | **0.630** | **0.844** |

Clustering (k = 3): K-Means SSE 6,167.4 (silhouette 0.451) vs Hierarchical SSE 6,740.9 (0.425).
Apriori: 1,050 frequent itemsets, 100 rules leading to churn, top lift 2.83.

## Using the GUI
1. Load data: the default dataset loads automatically, or upload a CSV in the sidebar.
2. Pick an analysis family and method, open **Parameters** to change thresholds / k / min_support / test size.
3. Click **Run Analysis**. Results show in tabs: Summary (metrics), Plots, Output Table (downloadable), Dataset Preview.
4. Classification has a **Compare All Models** option: ROC curves on one chart, metric bar chart and all confusion matrices.

## Re-running the notebook
Open `Telecom_Churn_Data_Mining.ipynb` in Jupyter or Colab (with the CSV in the same folder) and Run All (about 1-2 minutes).

## Run Locally (Windows)
Double-click **`run_app.bat`** — it launches Streamlit on `http://localhost:8501` and opens your browser automatically.

Or run from terminal:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `telco_clean.csv`, `Telco-Customer-Churn.csv`, and `.streamlit/config.toml` to a GitHub repository.
2. Go to https://share.streamlit.io -> **Create app** -> select your repository, branch, and main file path `app.py` -> **Deploy**.
