"""Streamlit GUI for the Telecom Customer Churn Data Mining Project."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    silhouette_score,
)
from mlxtend.frequent_patterns import apriori, association_rules

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
PALETTE = {0: "#2a9d8f", 1: "#e76f51"}
TELCO_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="Telecom Churn Data Mining Studio",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    """Load the cleaned default Telco dataset (falling back to raw local/URL if needed)."""
    if os.path.exists("telco_clean.csv"):
        return pd.read_csv("telco_clean.csv")
    if os.path.exists("Telco-Customer-Churn.csv"):
        return clean_telco_dataframe(pd.read_csv("Telco-Customer-Churn.csv"))
    return clean_telco_dataframe(pd.read_csv(TELCO_URL))


def clean_telco_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the project's cleaning steps to a raw Telco-like CSV or generic CSV."""
    df = raw_df.copy()
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(str).str.strip()

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "tenure" in df.columns:
            mask = df["TotalCharges"].isnull() & (df["tenure"] == 0)
            df.loc[mask, "TotalCharges"] = 0.0

    for id_col in ["customerID", "id", "ID"]:
        if id_col in df.columns:
            df = df.drop(columns=[id_col])

    const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if const_cols:
        df = df.drop(columns=const_cols)

    df = df.drop_duplicates().reset_index(drop=True)

    service_cols = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    present_service = [c for c in service_cols if c in df.columns]
    if present_service:
        df[present_service] = df[present_service].replace(
            {"No internet service": "No", "No phone service": "No"}
        )

    if "Churn" in df.columns and not pd.api.types.is_numeric_dtype(df["Churn"]):
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).fillna(df["Churn"])
    return df


def build_preprocessor(num_cols, cat_cols, scaler_choice: str) -> ColumnTransformer:
    """Create a leakage-safe preprocessing pipeline supporting missing values."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scaler_choice == "StandardScaler":
        num_steps.append(("sc", StandardScaler()))
    elif scaler_choice == "MinMaxScaler":
        num_steps.append(("sc", MinMaxScaler()))

    cat_steps = [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ]
    )


def compute_sse(X_scaled: np.ndarray, labels: np.ndarray) -> float:
    """Calculate total within-cluster Sum of Squared Errors (SSE)."""
    return float(
        sum(
            ((X_scaled[labels == c] - X_scaled[labels == c].mean(axis=0)) ** 2).sum()
            for c in np.unique(labels)
        )
    )


def pick_scatter_axes(df: pd.DataFrame, num_cols: list) -> tuple[str, str]:
    """Choose two informative continuous numeric columns for 2D scatter plots."""
    if {"tenure", "MonthlyCharges"}.issubset(num_cols):
        return "tenure", "MonthlyCharges"
    non_bin = [c for c in num_cols if df[c].nunique() > 2]
    if len(non_bin) >= 2:
        return non_bin[0], non_bin[1]
    return num_cols[0], num_cols[1]


def show_results_tabs(verdict_fn, plots_fn, table_df: pd.DataFrame, table_name: str, full_df: pd.DataFrame):
    """Render results cleanly inside organized tabs so nothing is hidden below the fold."""
    tab_summary, tab_plots, tab_table, tab_data = st.tabs(
        ["📈 Summary & Verdict", "📊 Visual Plots", "📋 Output Table", "🗂️ Dataset Preview"]
    )
    with tab_summary:
        verdict_fn()
    with tab_plots:
        plots_fn()
    with tab_table:
        st.subheader(table_name)
        st.download_button(
            "⬇️ Download Results as CSV",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{table_name.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )
        st.dataframe(table_df.head(300), width="stretch")
    with tab_data:
        st.write(f"**Rows:** {full_df.shape[0]:,} | **Columns:** {full_df.shape[1]}")
        st.dataframe(full_df.head(50), width="stretch")


def run_outlier_analysis(df: pd.DataFrame, method: str, feat: str, scatter_y: str, param: float):
    """Run univariate or multivariate outlier detection and render results."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        st.error("No numeric columns found for outlier detection.")
        return

    series = pd.to_numeric(df[feat], errors="coerce").fillna(df[feat].median())

    if method == "Z-Score Method":
        scores = ((series - series.mean()) / (series.std() + 1e-9)).abs()
        flags = scores > param
        score_label = f"|Z-Score| ({feat})"
        thr = param
    elif method == "Standard Deviation Method":
        scores = ((series - series.mean()) / (series.std() + 1e-9)).abs()
        flags = scores > param
        score_label = f"Std-Dev Distance ({feat})"
        thr = param
    elif method == "IQR Method":
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1 + 1e-9
        lower, upper = q1 - param * iqr, q3 + param * iqr
        scores = np.maximum(lower - series, series - upper)
        scores = np.where(scores > 0, scores / iqr, 0.0)
        flags = (series < lower) | (series > upper)
        score_label = f"IQR Excess ({feat})"
        thr = 0.0
    else:
        use_cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in num_cols]
        if len(use_cols) < 2:
            use_cols = num_cols[: min(4, len(num_cols))]
        Xn = df[use_cols].apply(pd.to_numeric, errors="coerce").fillna(df[use_cols].median()).values
        diff = Xn - Xn.mean(axis=0)
        cov = np.cov(Xn, rowvar=False) + np.eye(Xn.shape[1]) * 1e-6
        inv_cov = np.linalg.inv(cov)
        scores = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        thr = float(stats.chi2.ppf(param / 100.0, df=len(use_cols)))
        flags = scores > thr
        score_label = "Squared Mahalanobis Distance"

    n_out = int(flags.sum())
    pct_out = n_out / len(df) * 100.0

    res_df = df.copy()
    res_df.insert(0, "Is_Outlier", flags)
    res_df.insert(1, "Anomaly_Score", np.round(scores, 4))
    res_df = res_df.sort_values("Anomaly_Score", ascending=False)

    def render_verdict():
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Flagged Outliers", f"{n_out:,}")
        c3.metric("Outlier Rate", f"{pct_out:.2f}%")

        if n_out == 0:
            st.success(
                f"Good news: **{method}** found **0** extreme outliers in `{feat}` at this threshold — "
                "no data-entry errors detected."
            )
        else:
            msg = f"**{method}** flagged **{n_out:,} records ({pct_out:.2f}%)** above threshold `{thr:.2f}`."
            if "Churn" in df.columns and df["Churn"].nunique() == 2:
                y_bin = df["Churn"].astype(int)
                msg += (
                    f" Churn rate in flagged records is **{y_bin[flags].mean():.1%}** vs "
                    f"**{y_bin[~flags].mean():.1%}** in normal records (useful to tell real loyal/unusual profiles apart from errors)."
                )
            st.info(msg)

    def render_plots():
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.4, 4.2))
            ax1.hist(scores, bins=45, color="#6d6875", alpha=0.85)
            ax1.axvline(thr, color="#e63946", lw=2, ls="--", label=f"Threshold = {thr:.2f}")
            ax1.set_xlabel(score_label)
            ax1.set_ylabel("Count")
            ax1.set_title("Plot 1: Anomaly Score Histogram")
            ax1.legend()
            st.pyplot(fig1)
            plt.close(fig1)
            st.caption("Bars to the right of the red dashed line are flagged as outliers.")

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.4, 4.2))
            plot_df = df.copy()
            plot_df["Status"] = np.where(flags, "Outlier", "Normal")
            if len(plot_df) > 2500:
                plot_df = plot_df.sample(2500, random_state=RANDOM_STATE)
            sns.scatterplot(
                data=plot_df,
                x=feat,
                y=scatter_y,
                hue="Status",
                palette={"Normal": "#2a9d8f", "Outlier": "#e63946"},
                alpha=0.65,
                ax=ax2,
            )
            ax2.set_title(f"Plot 2: 2D Scatter ({feat} vs {scatter_y})")
            st.pyplot(fig2)
            plt.close(fig2)
            st.caption("Red points show where the flagged records sit relative to normal customers.")

    show_results_tabs(render_verdict, render_plots, res_df, "Outlier Detection Results", df)


def run_classification_analysis(
    df: pd.DataFrame,
    target_col: str,
    model_name: str,
    scaler_choice: str,
    weight_mode: str,
    test_size: float,
    prob_thr: float,
    params: dict,
):
    """Train/evaluate a classification pipeline and show clear metrics, plots, and predictions."""
    y_raw = df[target_col]
    if not pd.api.types.is_numeric_dtype(y_raw):
        uniques = sorted(y_raw.dropna().unique().tolist())
        if len(uniques) != 2:
            st.error("Please choose a binary target column (2 classes) for classification.")
            return
        pos_label = "Yes" if "Yes" in uniques else uniques[1]
        y = (y_raw == pos_label).astype(int)
    else:
        if y_raw.nunique() != 2:
            st.error("Please choose a binary target column (2 classes) for classification.")
            return
        y = (y_raw == y_raw.max()).astype(int)

    X = df.drop(columns=[target_col])
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    cw = "balanced" if weight_mode.startswith("Balanced") else None

    if model_name == COMPARE_ALL:
        run_model_comparison(X_train, X_test, y_train, y_test, num_cols, cat_cols, scaler_choice, cw, prob_thr, df)
        return

    clf = make_classifier(model_name, params, cw)
    pipe = Pipeline([("pre", build_preprocessor(num_cols, cat_cols, scaler_choice)), ("clf", clf)])
    pipe.fit(X_train, y_train)
    _render_single_model(model_name, pipe, X_test, y_test, prob_thr, num_cols, df)


# Tuned settings from the notebook's GridSearchCV, used when comparing all models side by side.
TUNED_PARAMS = {
    "Logistic Regression": {"C": 10.0},
    "KNN": {"k": 51, "weights": "uniform"},
    "Decision Tree": {"max_depth": 6, "min_samples_leaf": 50},
    "Random Forest": {"n_estimators": 300, "max_depth": 8},
    "Gradient Boosting": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
}
COMPARE_ALL = "Compare All Models"


def make_classifier(model_name: str, params: dict, cw):
    """Build one classifier from its name and parameters."""
    if model_name == "Logistic Regression":
        clf = LogisticRegression(C=params["C"], max_iter=3000, class_weight=cw)
    elif model_name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=params["k"], weights=params["weights"])
    elif model_name == "Decision Tree":
        clf = DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight=cw,
            random_state=RANDOM_STATE,
        )
    elif model_name == "Gradient Boosting":
        clf = GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            random_state=RANDOM_STATE,
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=5,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return clf


def run_model_comparison(X_train, X_test, y_train, y_test, num_cols, cat_cols, scaler_choice, cw, prob_thr, df):
    """Fit every classifier with its tuned settings and compare them on the same test set."""
    rows, probas, preds = [], {}, {}
    with st.spinner("Training all 5 models..."):
        for name, p in TUNED_PARAMS.items():
            pipe = Pipeline([
                ("pre", build_preprocessor(num_cols, cat_cols, scaler_choice)),
                ("clf", make_classifier(name, p, cw)),
            ]).fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            pred = (proba >= prob_thr).astype(int)
            probas[name], preds[name] = proba, pred
            rows.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, proba),
                "PR-AUC": average_precision_score(y_test, proba),
            })
    table = pd.DataFrame(rows).round(4)
    best = table.loc[table["ROC-AUC"].idxmax()]

    def render_verdict():
        st.success(
            f"Best ranking model on this test set: **{best['Model']}** "
            f"(ROC-AUC = **{best['ROC-AUC']:.3f}**, F1 = **{best['F1']:.3f}**)."
        )
        st.dataframe(table.set_index("Model"), width="stretch")

    def render_plots():
        c1, c2 = st.columns(2)
        with c1:
            fig1, ax1 = plt.subplots(figsize=(5.8, 4.6))
            for name, proba in probas.items():
                fpr, tpr, _ = roc_curve(y_test, proba)
                ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
            ax1.plot([0, 1], [0, 1], "k--", lw=1)
            ax1.set_xlabel("False Positive Rate")
            ax1.set_ylabel("True Positive Rate (Recall)")
            ax1.set_title("Plot 1: ROC Curves (all models)")
            ax1.legend(fontsize=8)
            st.pyplot(fig1)
            plt.close(fig1)
        with c2:
            fig2, ax2 = plt.subplots(figsize=(5.8, 4.6))
            table.set_index("Model")[["Precision", "Recall", "F1", "ROC-AUC"]].plot.bar(ax=ax2, rot=20, width=0.8)
            ax2.set_ylim(0, 1)
            ax2.set_title("Plot 2: Precision / Recall / F1 / AUC")
            ax2.legend(fontsize=8, loc="lower right")
            st.pyplot(fig2)
            plt.close(fig2)
        fig3, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 3.6))
        for ax, (name, pred) in zip(axes, preds.items()):
            ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Stayed", "Churned"]).plot(
                ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(name, fontsize=10)
        fig3.suptitle(f"Plot 3: Confusion Matrices (threshold = {prob_thr:.2f})")
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    show_results_tabs(render_verdict, render_plots, table, "Model Comparison", df)


def _render_single_model(model_name, pipe, X_test, y_test, prob_thr, num_cols, df):
    """Show metrics, plots and the prediction table for one fitted model."""
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= prob_thr).astype(int)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    roc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    out_df = X_test.copy()
    out_df.insert(0, "Actual", y_test.values)
    out_df.insert(1, "Predicted", pred)
    out_df.insert(2, "Churn_Probability", np.round(proba, 4))
    out_df.insert(3, "Correct?", np.where(y_test.values == pred, "Yes", "No"))
    out_df = out_df.sort_values("Churn_Probability", ascending=False)

    def render_verdict():
        quality = "Strong" if roc >= 0.80 else ("Moderate" if roc >= 0.70 else "Needs Tuning")
        st.success(
            f"**{model_name}** achieved **{acc:.1%} Accuracy** and **{roc:.3f} ROC-AUC ({quality})** "
            f"on {len(y_test):,} test customers. "
            f"Out of every 100 test customers, it predicted **{int(round(acc * 100))}** correctly."
        )

        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Accuracy", f"{acc:.1%}", help="Overall % of correct predictions (Stayed + Churned).")
        r1c2.metric("ROC-AUC", f"{roc:.3f}", help="Ranking quality from 0.5 (random) to 1.0 (perfect).")
        r1c3.metric("F1-Score", f"{f1:.3f}", help="Balance between Precision and Recall.")

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.metric("Precision", f"{prec:.1%}", help="When the model flags Churn=1, how often it is right.")
        r2c2.metric("Recall", f"{rec:.1%}", help="% of actual churners caught by the model.")
        r2c3.metric("PR-AUC", f"{pr_auc:.3f}", help="Precision-Recall area (best for imbalanced targets).")

        st.info(
            "**How to read this:** Use **Standard** mode (default) for highest overall **Accuracy (~80%)** and "
            "fewer false alarms. Switch to **Balanced** mode in *Advanced Parameters* if your goal is catching "
            "as many churners as possible (**higher Recall**)."
        )

    def render_plots():
        c1, c2 = st.columns(2)
        with c1:
            fig1, ax1 = plt.subplots(figsize=(5.5, 4.2))
            ConfusionMatrixDisplay(
                confusion_matrix(y_test, pred), display_labels=["Stayed (0)", "Churned (1)"]
            ).plot(ax=ax1, cmap="Blues", colorbar=False)
            ax1.set_title(f"Plot 1: Confusion Matrix (Threshold = {prob_thr:.2f})")
            st.pyplot(fig1)
            plt.close(fig1)
            st.caption("Top-left & bottom-right are correct predictions; off-diagonal boxes are errors.")

        with c2:
            fig2, ax2 = plt.subplots(figsize=(5.5, 4.2))
            fpr, tpr, _ = roc_curve(y_test, proba)
            ax2.plot(fpr, tpr, lw=2, color="#2a9d8f", label=f"ROC (AUC = {roc:.3f})")
            pre_c, rec_c, _ = precision_recall_curve(y_test, proba)
            ax2.plot(rec_c, pre_c, lw=2, color="#e76f51", label=f"PR (AP = {pr_auc:.3f})")
            ax2.plot([0, 1], [0, 1], "k--", lw=1)
            ax2.set_xlabel("False Positive Rate / Recall")
            ax2.set_ylabel("True Positive Rate / Precision")
            ax2.set_title("Plot 2: ROC & Precision-Recall Curves")
            ax2.legend()
            st.pyplot(fig2)
            plt.close(fig2)
            st.caption("Higher ROC curve toward top-left means better separation between Stayed and Churned.")

        c3, c4 = st.columns(2)
        with c3:
            fig3, ax3 = plt.subplots(figsize=(5.5, 4.0))
            ax3.hist(proba[y_test == 0], bins=25, alpha=0.65, color=PALETTE[0], label="Actual Stayed (0)")
            ax3.hist(proba[y_test == 1], bins=25, alpha=0.65, color=PALETTE[1], label="Actual Churned (1)")
            ax3.axvline(prob_thr, color="black", ls="--", lw=2, label=f"Threshold = {prob_thr:.2f}")
            ax3.set_xlabel("Predicted Churn Probability")
            ax3.set_ylabel("Customers")
            ax3.set_title("Plot 3: Probability Distribution")
            ax3.legend()
            st.pyplot(fig3)
            plt.close(fig3)
            st.caption("Customers to the right of the dashed line are predicted to churn.")

        with c4:
            if len(num_cols) >= 2:
                x_ax, y_ax = pick_scatter_axes(df, num_cols)
                fig4, ax4 = plt.subplots(figsize=(5.5, 4.0))
                vis_df = X_test.copy()
                vis_df["Predicted"] = np.where(pred == 1, "Churned (1)", "Stayed (0)")
                if len(vis_df) > 1500:
                    vis_df = vis_df.sample(1500, random_state=RANDOM_STATE)
                sns.scatterplot(
                    data=vis_df,
                    x=x_ax,
                    y=y_ax,
                    hue="Predicted",
                    palette={"Stayed (0)": PALETTE[0], "Churned (1)": PALETTE[1]},
                    alpha=0.6,
                    ax=ax4,
                )
                ax4.set_title(f"Plot 4: 2D Test Scatter ({x_ax} vs {y_ax})")
                st.pyplot(fig4)
                plt.close(fig4)
                st.caption("Each dot is a test customer colored by the model's prediction.")

    show_results_tabs(render_verdict, render_plots, out_df, "Classification Predictions (Test Set)", df)


def run_clustering_analysis(
    df: pd.DataFrame, method: str, feat_cols: list, k: int, scaler_choice: str
):
    """Run K-Means or Hierarchical clustering and show SSE, silhouette, and plots."""
    if len(feat_cols) < 2:
        st.error("Please select at least 2 numeric features for clustering.")
        return

    X_num = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(df[feat_cols].median()).values
    if scaler_choice == "StandardScaler":
        Xs = StandardScaler().fit_transform(X_num)
    elif scaler_choice == "MinMaxScaler":
        Xs = MinMaxScaler().fit_transform(X_num)
    else:
        Xs = X_num

    if method == "K-Means":
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        labels = model.labels_
        sse = float(model.inertia_)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs)
        labels = model.labels_
        sse = compute_sse(Xs, labels)

    sil = float(silhouette_score(Xs, labels))

    labeled_df = df.copy()
    labeled_df.insert(0, "Cluster", labels)
    agg_dict = {c: "mean" for c in feat_cols}
    if "Churn" in df.columns:
        agg_dict["Churn"] = "mean"
    profile = labeled_df.groupby("Cluster").agg(agg_dict).round(2)
    profile.insert(0, "Customers", labeled_df.groupby("Cluster").size())

    def render_verdict():
        c1, c2, c3 = st.columns(3)
        c1.metric("Clusters (k)", k)
        c2.metric("SSE (Error)", f"{sse:,.1f}", help="Sum of Squared Error: lower SSE means tighter, more compact clusters.")
        c3.metric("Silhouette Score", f"{sil:.3f}", help="From -1 to +1; higher means cleaner separation (>0.40 is good).")

        qual = "well-separated" if sil >= 0.40 else "overlapping"
        st.success(
            f"**{method} (k = {k})** produced **{qual}** customer segments with Silhouette = **{sil:.3f}** "
            f"and SSE = **{sse:,.1f}**."
        )
        st.subheader("Segment Profile Summary")
        st.dataframe(profile, width="stretch")

    def render_plots():
        p1, p2 = st.columns(2)
        with p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.4))
            vis = df[feat_cols[:2]].copy()
            vis["Cluster"] = labels.astype(str)
            if len(vis) > 2500:
                vis = vis.sample(2500, random_state=RANDOM_STATE)
            sns.scatterplot(
                data=vis, x=feat_cols[0], y=feat_cols[1], hue="Cluster", palette="Set2", alpha=0.65, ax=ax1
            )
            ax1.set_title(f"Plot 1: {method} Clusters ({feat_cols[0]} vs {feat_cols[1]})")
            st.pyplot(fig1)
            plt.close(fig1)
            st.caption("Colors show how customers group naturally without using labels.")

        with p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.4))
            if method == "K-Means":
                ks = list(range(1, 9))
                inertias = [KMeans(n_clusters=kv, n_init=10, random_state=RANDOM_STATE).fit(Xs).inertia_ for kv in ks]
                ax2.plot(ks, inertias, marker="o", color="#2a9d8f")
                ax2.axvline(k, color="#e76f51", ls="--", label=f"Selected k = {k}")
                ax2.set_xlabel("Number of clusters (k)")
                ax2.set_ylabel("SSE (Inertia)")
                ax2.set_title("Plot 2: Elbow Curve (SSE vs k)")
                ax2.legend()
                st.caption("Look for the 'elbow' bend where adding more clusters slows down SSE improvement.")
            else:
                sample_n = min(150, len(Xs))
                idx = np.random.RandomState(RANDOM_STATE).choice(len(Xs), sample_n, replace=False)
                dendrogram(linkage(Xs[idx], method="ward"), truncate_mode="lastp", p=20, ax=ax2)
                ax2.set_title("Plot 2: Hierarchical Dendrogram (150-row sample)")
                st.caption("Shows how individual customers merge step by step into main clusters.")
            st.pyplot(fig2)
            plt.close(fig2)

    show_results_tabs(render_verdict, render_plots, labeled_df, "Clustered Customers", df)


def run_apriori_analysis(
    df: pd.DataFrame, min_support: float, min_confidence: float, sort_by: str, churn_only: bool
):
    """Build one-hot basket table, run Apriori, and display rules + evaluation plots."""
    default_basket = [
        "Contract",
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
        "PaymentMethod",
        "PaperlessBilling",
    ]
    cat_cols = [c for c in default_basket if c in df.columns]
    if not cat_cols:
        cat_cols = [c for c in df.select_dtypes(exclude="number").columns if df[c].nunique() <= 10][:6]

    if not cat_cols:
        st.error("No suitable categorical columns found for Apriori association rules.")
        return

    basket_df = df[cat_cols].astype(str).copy()
    if "tenure" in df.columns:
        basket_df["TenureGroup"] = pd.cut(
            pd.to_numeric(df["tenure"], errors="coerce").fillna(0),
            [-1, 12, 24, 48, 1000],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)
    if "Churn" in df.columns:
        basket_df["Churn"] = df["Churn"].map({1: "Yes", 0: "No"}).fillna(df["Churn"].astype(str))

    basket = pd.get_dummies(basket_df, prefix_sep="=").astype(bool)
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        st.warning("No frequent itemsets found. Try lowering min_support in Parameters.")
        return

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence, num_itemsets=len(basket))
    if rules.empty:
        st.warning("No rules met the confidence threshold. Try lowering min_confidence in Parameters.")
        return

    rules["antecedents"] = rules["antecedents"].apply(lambda s: " + ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: " + ".join(sorted(s)))

    if churn_only and "Churn=Yes" in basket.columns:
        rules = rules[rules["consequents"] == "Churn=Yes"]

    if rules.empty:
        st.warning("No rules matched Churn=Yes with current thresholds. Lower thresholds or uncheck filter.")
        return

    rules = rules.sort_values(sort_by, ascending=False)[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].reset_index(drop=True)

    def render_verdict():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frequent Itemsets", len(freq))
        c2.metric("Rules Found", len(rules))
        c3.metric("Max Confidence", f"{rules['confidence'].max():.1%}")
        c4.metric("Max Lift", f"{rules['lift'].max():.2f}x", help="Lift > 1 means stronger than random chance.")

        top_r = rules.iloc[0]
        st.success(
            f"**Strongest Rule:** `{top_r['antecedents']}` → `{top_r['consequents']}` "
            f"(**Confidence = {top_r['confidence']:.1%}**, **Lift = {top_r['lift']:.2f}x** baseline rate)."
        )

    def render_plots():
        p1, p2 = st.columns(2)
        with p1:
            top = rules.head(10).iloc[::-1]
            fig1, ax1 = plt.subplots(figsize=(7.0, 4.6))
            ax1.barh(top["antecedents"] + " -> " + top["consequents"], top[sort_by], color="#e76f51")
            ax1.set_xlabel(sort_by.capitalize())
            ax1.set_title(f"Plot 1: Top 10 Rules Ordered by {sort_by.capitalize()}")
            st.pyplot(fig1)
            plt.close(fig1)
            st.caption("Longer bars indicate stronger patterns.")

        with p2:
            fig2, ax2 = plt.subplots(figsize=(6.0, 4.6))
            sc = ax2.scatter(
                rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", alpha=0.75, s=55
            )
            plt.colorbar(sc, ax=ax2, label="Lift")
            ax2.set_xlabel("Support")
            ax2.set_ylabel("Confidence")
            ax2.set_title("Plot 2: Support vs Confidence (Color = Lift)")
            st.pyplot(fig2)
            plt.close(fig2)
            st.caption("Top-right bright yellow dots are common, high-confidence, high-lift rules.")

    show_results_tabs(render_verdict, render_plots, rules.round(4), "Apriori Association Rules", df)


def main():
    st.title("📊 Telecom Customer Churn — Data Mining Studio")
    st.caption(
        "Choose a task in the left sidebar, click **🚀 Run Analysis**, and explore **Summary**, **Plots**, and **Output Table** below."
    )

    # Sidebar Step 1: Load Data
    st.sidebar.header("1. Data")
    uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
    use_default = st.sidebar.button("Use Default Telco Dataset (1-Click)", width="stretch")

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.session_state["df"] = clean_telco_dataframe(raw_df)
        st.session_state["data_source"] = f"Uploaded: {uploaded.name}"
    elif use_default or "df" not in st.session_state:
        st.session_state["df"] = load_default_dataset()
        st.session_state["data_source"] = "Default: Telco Customer Churn"

    df = st.session_state["df"]
    st.sidebar.success(f"{st.session_state['data_source']} ({df.shape[0]:,} × {df.shape[1]})")

    # Sidebar Step 2: Choose Analysis & Method
    st.sidebar.header("2. Analysis")
    task_family = st.sidebar.selectbox(
        "Analysis Family",
        ["Classification", "Outlier Detection", "Clustering", "Association Rules (Apriori)"],
    )

    num_cols = df.select_dtypes(include="number").columns.tolist()
    params = {}

    if task_family == "Classification":
        model_name = st.sidebar.selectbox(
            "Model",
            ["Logistic Regression", "Random Forest", "Gradient Boosting", "KNN", "Decision Tree", COMPARE_ALL],
        )
    elif task_family == "Outlier Detection":
        method = st.sidebar.selectbox(
            "Method",
            ["Mahalanobis Distance", "Z-Score Method", "IQR Method", "Standard Deviation Method"],
        )
    elif task_family == "Clustering":
        method = st.sidebar.selectbox("Method", ["K-Means", "Hierarchical Clustering"])
        k = st.sidebar.slider("Clusters (k)", 2, 8, 3)
    else:
        min_support = st.sidebar.slider("min_support", 0.01, 0.30, 0.05, 0.01)
        min_confidence = st.sidebar.slider("min_confidence", 0.10, 0.95, 0.50, 0.05)

    # Prominent Run button right in view (no scrolling needed)
    run_clicked = st.sidebar.button("🚀 Run Analysis", type="primary", width="stretch")

    # Advanced Parameters neatly tucked in an expander
    with st.sidebar.expander("⚙️ Parameters", expanded=False):
        if task_family == "Classification":
            default_target = df.columns.get_loc("Churn") if "Churn" in df.columns else len(df.columns) - 1
            target_col = st.selectbox("Target Column", df.columns.tolist(), index=default_target)
            weight_mode = st.radio(
                "Optimization Mode",
                ["Standard (Best Accuracy ~80%)", "Balanced (Higher Recall ~79%)"],
                index=0,
            )
            scaler_choice = st.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "None"])
            test_size = st.slider("Test Size", 0.10, 0.40, 0.20, 0.05)
            prob_thr = st.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05)
            if model_name == COMPARE_ALL:
                st.caption("Each model uses the tuned settings found by GridSearchCV in the notebook.")
            elif model_name == "Logistic Regression":
                params["C"] = st.select_slider("Regularization (C)", options=[0.01, 0.1, 1.0, 10.0], value=1.0)
            elif model_name == "KNN":
                params["k"] = st.slider("n_neighbors (k)", 3, 51, 21, 2)
                params["weights"] = st.selectbox("Weights", ["uniform", "distance"])
            elif model_name == "Decision Tree":
                params["max_depth"] = st.slider("max_depth", 2, 15, 5)
                params["min_samples_leaf"] = st.slider("min_samples_leaf", 2, 50, 20)
            elif model_name == "Gradient Boosting":
                params["n_estimators"] = st.slider("n_estimators", 50, 300, 150, 50)
                params["learning_rate"] = st.select_slider("learning_rate", options=[0.03, 0.05, 0.1, 0.2], value=0.05)
                params["max_depth"] = st.slider("max_depth", 2, 6, 3)
            else:
                params["n_estimators"] = st.slider("n_estimators", 50, 400, 200, 50)
                params["max_depth"] = st.slider("max_depth", 3, 20, 8)
        elif task_family == "Outlier Detection":
            cont_cols = [c for c in num_cols if df[c].nunique() > 2] or num_cols
            feat = st.selectbox(
                "Primary Feature", cont_cols,
                index=cont_cols.index("TotalCharges") if "TotalCharges" in cont_cols else 0,
            )
            scatter_y = st.selectbox(
                "Y-Axis Feature", cont_cols,
                index=cont_cols.index("tenure") if "tenure" in cont_cols else min(1, len(cont_cols) - 1),
            )
            if method == "Z-Score Method":
                param = st.slider("Z-Score Threshold (|z|)", 1.5, 5.0, 3.0, 0.1)
            elif method == "Standard Deviation Method":
                param = st.slider("Std-Dev Multiplier (k)", 1.0, 4.0, 2.0, 0.1)
            elif method == "IQR Method":
                param = st.slider("IQR Multiplier (k)", 1.0, 3.0, 1.5, 0.1)
            else:
                param = st.slider("Chi-Square Percentile (%)", 90.0, 99.9, 99.0, 0.5)
        elif task_family == "Clustering":
            default_feats = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in num_cols]
            if len(default_feats) < 2:
                default_feats = num_cols[:3]
            feat_cols = st.multiselect("Features", num_cols, default=default_feats)
            scaler_choice = st.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "None"])
        else:
            sort_by = st.selectbox("Sort Rules By", ["lift", "confidence", "support"])
            churn_only = st.checkbox("Only Rules Leading to Churn=Yes", value=("Churn" in df.columns))

    # Collect the current choices; results are produced only when Run is clicked.
    if task_family == "Classification":
        cfg = dict(target_col=target_col, model_name=model_name, scaler_choice=scaler_choice,
                   weight_mode=weight_mode, test_size=test_size, prob_thr=prob_thr, params=params)
        runner = run_classification_analysis
    elif task_family == "Outlier Detection":
        cfg = dict(method=method, feat=feat, scatter_y=scatter_y, param=param)
        runner = run_outlier_analysis
    elif task_family == "Clustering":
        cfg = dict(method=method, feat_cols=feat_cols, k=k, scaler_choice=scaler_choice)
        runner = run_clustering_analysis
    else:
        cfg = dict(min_support=min_support, min_confidence=min_confidence, sort_by=sort_by, churn_only=churn_only)
        runner = run_apriori_analysis
    current = {"family": task_family, "data": st.session_state["data_source"], "cfg": cfg}

    if run_clicked:
        st.session_state["last_run"] = current
    last = st.session_state.get("last_run")
    if last is None or last["family"] != task_family or last["data"] != current["data"]:
        st.info("Choose the method and its parameters in the sidebar, then click **🚀 Run Analysis**.")
        return
    if last != current:
        st.warning("Parameters changed since the last run. Click **🚀 Run Analysis** to update the results.")
    runner(df, **last["cfg"])


if __name__ == "__main__":
    main()
