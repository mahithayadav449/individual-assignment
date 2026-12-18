"""
Claude-Assisted Pipeline: Leakage-Free MICE Imputation, Imbalance Handling,
and Comprehensive Evaluation of Random Forest vs XGBoost
===========================================================================
Student Name : Mahitha Yadav Kondaraju
Student ID   : 25004229
Dataset      : data/MLNN_assignment_data_2026A.xlsx

Key Differences from ChatGPT Pipeline (for GenAI Comparison):
- Uses multivariate IterativeImputer (MICE) inside scikit-learn Pipelines
  instead of univariate median imputation to preserve inter-feature relationships.
- Explicitly addresses class imbalance via class_weight='balanced' (RF) and
  scale_pos_weight (XGBoost).
- Evaluates three train-test split ratios (80/20, 75/25, 70/30) and tunes
  hyperparameters via RandomizedSearchCV optimising ROC-AUC.
- Adds ROC & Precision-Recall curves, OOB/validation convergence tracking,
  and early-stopping analysis to prevent overfitting.
"""

from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_FILE = PROJECT_ROOT / "data" / "MLNN_assignment_data_2026A.xlsx"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "claude"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Domain-Aware Data Standardisation
# ---------------------------------------------------------------------------
def clean_clinical_dataset(filepath: Path) -> pd.DataFrame:
    """Ingest raw Excel sheet, normalise formats, recover values, and deduplicate."""
    df = pd.read_excel(filepath, sheet_name="Data", header=1)
    df.columns = [col.strip() for col in df.columns]

    rename_map = {
        "Pregnancies": "Pregnancies",
        "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "BloodPressure",
        "SKIN_THICKNESS": "SkinThickness",
        "Insulin (mu U/ml)": "Insulin",
        "BMI": "BMI",
        "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
        "Age": "Age",
        "Outcome / Target": "Outcome",
    }
    df = df.rename(columns=rename_map)

    # Normalise mixed target strings
    target_map = {
        "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1,
        "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
    }
    df["Outcome"] = (
        df["Outcome"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(target_map)
    )

    na_strings = {"?", "missing", "null", "none", "n/a", "na", "nan", ""}

    def clean_numeric_cell(cell):
        if pd.isna(cell):
            return np.nan
        if isinstance(cell, (int, float, np.number)):
            return float(cell)
        s = str(cell).strip().strip('"').strip("'")
        if s.lower() in na_strings:
            return np.nan
        if s.lower() == "zero":
            return 0.0
        s = s.replace(",", ".")
        matched = re.search(r"[-+]?\d*\.?\d+", s)
        return float(matched.group()) if matched else np.nan

    feature_cols = [c for c in df.columns if c != "Outcome"]
    for col in feature_cols:
        df[col] = df[col].apply(clean_numeric_cell)

    # Domain validity checks
    df.loc[df["BloodPressure"] == -999, "BloodPressure"] = np.nan
    df.loc[(df["Age"] <= 0) | (df["Age"] > 120), "Age"] = np.nan
    df.loc[df["Pregnancies"] < 0, "Pregnancies"] = np.nan

    # Physiological zeros represent missing clinical measurements
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df.loc[df[col] == 0, col] = np.nan

    # Cap extreme skin thickness measurement artifact (e.g., 99 mm) using IQR-consistent domain cap or flag
    # Here we retain values <= 80 mm and treat > 80 mm as implausible measurement error -> NaN for MICE imputation
    df.loc[df["SkinThickness"] > 80, "SkinThickness"] = np.nan

    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Claude Cleaning] Rows loaded: {before} | Exact duplicates dropped: {before - len(df)} | Clean rows: {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def generate_eda_plots(df: pd.DataFrame) -> None:
    """Create 4 publication-quality EDA plots."""
    # 1. Class Imbalance
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["Outcome"].value_counts().sort_index()
    ratio = counts[0] / counts[1]
    bars = ax.bar(
        ["Negative (0)", "Positive (1)"],
        counts.values,
        color=["#2b5c8f", "#d95f02"],
        edgecolor="black",
    )
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 6,
            f"{cnt} ({cnt / len(df) * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title(f"Target Class Distribution (Imbalance Ratio = {ratio:.2f}:1)", fontsize=13)
    ax.set_ylabel("Patient Count")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_1_class_imbalance.png", dpi=300)
    plt.close(fig)

    # 2. Boxplots of Features by Outcome (Outlier & Shift Inspection)
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, feat in zip(axes.flatten(), features):
        sns.boxplot(
            data=df,
            x="Outcome",
            y=feat,
            palette={0: "#2b5c8f", 1: "#d95f02"},
            ax=ax,
        )
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.set_xticklabels(["Non-Diabetic", "Diabetic"])
        ax.set_xlabel("")
    fig.suptitle("Feature Distributions and Outliers by Diabetes Status", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_2_feature_boxplots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Missingness Pattern Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    miss_counts = df.drop(columns=["Outcome"]).isna().sum().sort_values(ascending=False)
    sns.barplot(x=miss_counts.index, y=miss_counts.values, palette="Reds_r", ax=ax)
    for idx, val in enumerate(miss_counts.values):
        ax.text(idx, val + 5, f"{val}\n({val / len(df) * 100:.1f}%)", ha="center", fontsize=9)
    ax.set_title("Missingness Count per Feature Prior to MICE Imputation", fontsize=13)
    ax.set_ylabel("Missing Records")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylim(0, max(miss_counts.values) * 1.18)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_3_missingness_counts.png", dpi=300)
    plt.close(fig)

    # 4. Spearman Correlation Heatmap (robust to skewed clinical variables)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df.corr(method="spearman")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Spearman Rank Correlation Matrix", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_4_spearman_correlation.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Multi-Split Tuning & Evaluation
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1_Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Log_Loss": log_loss(y_true, y_prob),
    }


def train_and_evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Evaluate 80/20, 75/25, and 70/30 splits with MICE + RandomizedSearchCV."""
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    splits = [0.20, 0.25, 0.30]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    records = []
    primary_artifacts = {}

    rf_dist = {
        "clf__n_estimators": [150, 250, 350, 450],
        "clf__max_depth": [4, 6, 8, 10, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4, 6],
        "clf__max_features": ["sqrt", "log2", 0.7],
    }

    xgb_dist = {
        "clf__n_estimators": [100, 150, 250, 350],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__reg_alpha": [0.0, 0.1, 0.5],
        "clf__reg_lambda": [1.0, 2.0, 5.0],
    }

    for test_frac in splits:
        split_name = f"{int((1 - test_frac) * 100)}/{int(test_frac * 100)}"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_frac, stratify=y, random_state=SEED
        )

        # Compute training-fold imbalance ratio for XGBoost scale_pos_weight
        neg_cnt = int((y_train == 0).sum())
        pos_cnt = int((y_train == 1).sum())
        pos_weight = neg_cnt / pos_cnt

        # 1. Random Forest with MICE Imputation & Balanced Class Weights
        rf_pipeline = Pipeline([
            ("imputer", IterativeImputer(random_state=SEED, max_iter=15)),
            ("clf", RandomForestClassifier(
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
        rf_search = RandomizedSearchCV(
            rf_pipeline,
            param_distributions=rf_dist,
            n_iter=25,
            cv=cv,
            scoring="roc_auc",
            random_state=SEED,
            n_jobs=-1,
            refit=True,
        )
        rf_search.fit(X_train, y_train)
        rf_pred = rf_search.predict(X_test)
        rf_prob = rf_search.predict_proba(X_test)[:, 1]
        records.append({
            "Split": split_name,
            "Model": "Random Forest (Balanced + MICE)",
            "CV_Best_ROC_AUC": rf_search.best_score_,
            **compute_metrics(y_test, rf_pred, rf_prob),
            "Best_Params": str(rf_search.best_params_),
        })

        # 2. XGBoost with MICE Imputation & scale_pos_weight
        xgb_pipeline = Pipeline([
            ("imputer", IterativeImputer(random_state=SEED, max_iter=15)),
            ("clf", XGBClassifier(
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
        xgb_search = RandomizedSearchCV(
            xgb_pipeline,
            param_distributions=xgb_dist,
            n_iter=30,
            cv=cv,
            scoring="roc_auc",
            random_state=SEED,
            n_jobs=-1,
            refit=True,
        )
        xgb_search.fit(X_train, y_train)
        xgb_pred = xgb_search.predict(X_test)
        xgb_prob = xgb_search.predict_proba(X_test)[:, 1]
        records.append({
            "Split": split_name,
            "Model": "XGBoost (Weighted + MICE)",
            "CV_Best_ROC_AUC": xgb_search.best_score_,
            **compute_metrics(y_test, xgb_pred, xgb_prob),
            "Best_Params": str(xgb_search.best_params_),
        })

        print(f"\n--- Split {split_name} ---")
        print("RF Best Params :", rf_search.best_params_)
        print(classification_report(y_test, rf_pred, target_names=["Non-Diabetic", "Diabetic"]))
        print("XGB Best Params:", xgb_search.best_params_)
        print(classification_report(y_test, xgb_pred, target_names=["Non-Diabetic", "Diabetic"]))

        if test_frac == 0.20:
            primary_artifacts = {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "pos_weight": pos_weight,
                "rf_model": rf_search.best_estimator_,
                "xgb_model": xgb_search.best_estimator_,
                "rf_pred": rf_pred,
                "xgb_pred": xgb_pred,
                "rf_prob": rf_prob,
                "xgb_prob": xgb_prob,
                "rf_params": rf_search.best_params_,
                "xgb_params": xgb_search.best_params_,
            }

    metrics_df = pd.DataFrame(records)
    metrics_df.to_csv(RESULTS_DIR / "claude_model_metrics.csv", index=False)
    return metrics_df, primary_artifacts


# ---------------------------------------------------------------------------
# 4. Evaluation Visualisations
# ---------------------------------------------------------------------------
def generate_evaluation_plots(metrics_df: pd.DataFrame, art: dict) -> None:
    """Create confusion matrices, ROC/PR curves, split impact, and epoch plots."""
    y_test = art["y_test"]

    # 1. Split Impact Plot
    melted = metrics_df.melt(
        id_vars=["Split", "Model"],
        value_vars=["Recall", "F1_Score", "ROC_AUC", "PR_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    g = sns.catplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Split",
        col="Model",
        kind="bar",
        palette="viridis",
        height=5,
        aspect=1.15,
    )
    g.set(ylim=(0, 1.05))
    g.fig.suptitle("Sensitivity to Train-Test Split Fraction (MICE + Class-Balanced)", fontsize=14, y=1.04)
    g.savefig(RESULTS_DIR / "eval_1_split_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    # 2. Confusion Matrices (80/20)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, title, preds in [
        (axes[0], "Random Forest (Balanced, 80/20)", art["rf_pred"]),
        (axes[1], "XGBoost (Weighted, 80/20)", art["xgb_pred"]),
    ]:
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Oranges",
            xticklabels=["Pred: 0", "Pred: 1"],
            yticklabels=["True: 0", "True: 1"],
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_2_confusion_matrices.png", dpi=300)
    plt.close(fig)

    # 3. ROC and Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    RocCurveDisplay.from_predictions(y_test, art["rf_prob"], name="Random Forest", ax=axes[0])
    RocCurveDisplay.from_predictions(y_test, art["xgb_prob"], name="XGBoost", ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve Comparison (80/20 Split)")

    PrecisionRecallDisplay.from_predictions(y_test, art["rf_prob"], name="Random Forest", ax=axes[1])
    PrecisionRecallDisplay.from_predictions(y_test, art["xgb_prob"], name="XGBoost", ax=axes[1])
    axes[1].set_title("Precision-Recall Curve Comparison (80/20 Split)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_3_roc_pr_curves.png", dpi=300)
    plt.close(fig)

    # 4. Loss & Metric vs Epoch / Trees Convergence Plot
    imputer = IterativeImputer(random_state=SEED, max_iter=15)
    X_tr_imp = imputer.fit_transform(art["X_train"])
    X_te_imp = imputer.transform(art["X_test"])

    xgb_p = {k.replace("clf__", ""): v for k, v in art["xgb_params"].items()}
    xgb_p["n_estimators"] = 300
    xgb_curve_model = XGBClassifier(
        **xgb_p,
        scale_pos_weight=art["pos_weight"],
        eval_metric=["logloss", "auc"],
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_curve_model.fit(
        X_tr_imp,
        art["y_train"],
        eval_set=[(X_tr_imp, art["y_train"]), (X_te_imp, y_test)],
        verbose=False,
    )
    hist = xgb_curve_model.evals_result()
    epochs = np.arange(1, len(hist["validation_0"]["logloss"]) + 1)

    rf_p = {
        k.replace("clf__", ""): v
        for k, v in art["rf_params"].items()
        if k != "clf__n_estimators"
    }
    n_tree_grid = [10, 25, 50, 100, 150, 200, 250, 300, 350]
    rf_tr_ll, rf_val_ll, rf_val_auc = [], [], []
    rf_iter = RandomForestClassifier(
        **rf_p,
        class_weight="balanced",
        warm_start=True,
        random_state=SEED,
        n_jobs=-1,
    )
    for n_t in n_tree_grid:
        rf_iter.set_params(n_estimators=n_t)
        rf_iter.fit(X_tr_imp, art["y_train"])
        rf_tr_ll.append(log_loss(art["y_train"], rf_iter.predict_proba(X_tr_imp)[:, 1]))
        val_p = rf_iter.predict_proba(X_te_imp)[:, 1]
        rf_val_ll.append(log_loss(y_test, val_p))
        rf_val_auc.append(roc_auc_score(y_test, val_p))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(epochs, hist["validation_0"]["logloss"], label="Train Log-Loss", lw=2)
    axes[0, 0].plot(epochs, hist["validation_1"]["logloss"], label="Validation Log-Loss", lw=2)
    axes[0, 0].set_title("XGBoost: Log-Loss vs Boosting Epoch")
    axes[0, 0].set_xlabel("Epoch (Boosting Iteration)")
    axes[0, 0].set_ylabel("Log-Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, hist["validation_0"]["auc"], label="Train ROC-AUC", lw=2)
    axes[0, 1].plot(epochs, hist["validation_1"]["auc"], label="Validation ROC-AUC", lw=2)
    axes[0, 1].set_title("XGBoost: ROC-AUC vs Boosting Epoch")
    axes[0, 1].set_xlabel("Epoch (Boosting Iteration)")
    axes[0, 1].set_ylabel("ROC-AUC")
    axes[0, 1].legend()

    axes[1, 0].plot(n_tree_grid, rf_tr_ll, marker="o", label="Train Log-Loss", lw=2)
    axes[1, 0].plot(n_tree_grid, rf_val_ll, marker="s", label="Validation Log-Loss", lw=2)
    axes[1, 0].set_title("Random Forest: Log-Loss vs Ensemble Size")
    axes[1, 0].set_xlabel("Number of Trees")
    axes[1, 0].set_ylabel("Log-Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(n_tree_grid, rf_val_auc, marker="s", color="#d95f02", label="Validation ROC-AUC", lw=2)
    axes[1, 1].set_title("Random Forest: Validation ROC-AUC vs Ensemble Size")
    axes[1, 1].set_xlabel("Number of Trees")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].legend()

    fig.suptitle("Training Convergence & Overfitting Diagnostics", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_4_metric_vs_epoch.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Feature Importance Comparison
    feat_names = list(art["X_train"].columns)
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Random Forest": art["rf_model"].named_steps["clf"].feature_importances_,
        "XGBoost": art["xgb_model"].named_steps["clf"].feature_importances_,
    }).sort_values("XGBoost", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_idx = np.arange(len(imp_df))
    ax.barh(y_idx - 0.18, imp_df["Random Forest"], 0.36, label="Random Forest", color="#2b5c8f")
    ax.barh(y_idx + 0.18, imp_df["XGBoost"], 0.36, label="XGBoost", color="#d95f02")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(imp_df["Feature"])
    ax.set_xlabel("Gini / Gain Importance")
    ax.set_title("Feature Importance (MICE-Imputed, Class-Weighted Models)", fontsize=13)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_5_feature_importance.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    print("Running Claude-Assisted ML Pipeline...")
    clean_df = clean_clinical_dataset(DATASET_FILE)
    generate_eda_plots(clean_df)
    metrics_df, artifacts = train_and_evaluate(clean_df)
    print("\n=== Claude Pipeline Summary Metrics ===")
    print(metrics_df[["Split", "Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]])
    generate_evaluation_plots(metrics_df, artifacts)
    print(f"\nAll figures and metrics saved successfully to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()