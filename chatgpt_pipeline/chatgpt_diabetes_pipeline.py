"""
ChatGPT-Assisted Pipeline: Data Cleaning, EDA, Random Forest, and XGBoost
=========================================================================
Student Name : Mahitha Yadav Kondaraju
Student ID   : 25004229
Dataset      : data/MLNN_assignment_data_2026A.xlsx
"""

from pathlib import Path
import re
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", context="notebook")

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "MLNN_assignment_data_2026A.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs" / "chatgpt"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Data Loading & Format Standardisation
# ---------------------------------------------------------------------------
def load_and_clean_dataset(filepath: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Excel dataset (header on row 2) and standardise all columns."""
    raw_df = pd.read_excel(filepath, sheet_name="Data", header=1)
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    column_mapping = {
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
    raw_df = raw_df.rename(columns=column_mapping)
    cleaned_df = raw_df.copy()

    positive_tokens = {"1", "1.0", "positive", "pos", "yes", "true"}
    negative_tokens = {"0", "0.0", "negative", "neg", "no", "false"}

    def parse_outcome(val):
        if pd.isna(val):
            return np.nan
        token = str(val).strip().lower()
        if token in positive_tokens:
            return 1
        if token in negative_tokens:
            return 0
        return np.nan

    cleaned_df["Outcome"] = cleaned_df["Outcome"].apply(parse_outcome)

    missing_tokens = {"?", "missing", "null", "none", "n/a", "na", ""}

    def parse_numeric(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float, np.number)):
            return float(val)

        text = str(val).strip().replace('"', "").replace("'", "")
        if text.lower() in missing_tokens:
            return np.nan
        if text.lower() == "zero":
            return 0.0

        text = text.replace(",", ".")
        match = re.search(r"[-+]?\d*\.?\d+", text)
        return float(match.group()) if match else np.nan

    feature_cols = [c for c in cleaned_df.columns if c != "Outcome"]
    for col in feature_cols:
        cleaned_df[col] = cleaned_df[col].apply(parse_numeric)

    # Handle sentinel and physiologically impossible values
    cleaned_df.loc[cleaned_df["BloodPressure"] == -999, "BloodPressure"] = np.nan
    cleaned_df.loc[(cleaned_df["Age"] <= 0) | (cleaned_df["Age"] > 120), "Age"] = np.nan
    cleaned_df.loc[cleaned_df["Pregnancies"] < 0, "Pregnancies"] = np.nan

    zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_as_missing_cols:
        cleaned_df.loc[cleaned_df[col] == 0, col] = np.nan

    cleaned_df = cleaned_df.dropna(subset=["Outcome"]).copy()
    cleaned_df["Outcome"] = cleaned_df["Outcome"].astype(int)

    n_before_dedup = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
    n_dups_removed = n_before_dedup - len(cleaned_df)

    print(f"[ChatGPT Cleaning] Raw rows: {len(raw_df)} | Duplicates removed: {n_dups_removed} | Final rows: {len(cleaned_df)}")
    print("[ChatGPT Cleaning] Missing values per column after format recovery:")
    print(cleaned_df.isna().sum())

    return raw_df, cleaned_df


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def perform_eda(df: pd.DataFrame) -> None:
    """Generate and save well-formatted EDA plots."""
    # Plot 1: Class Imbalance
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["Outcome"].value_counts().sort_index()
    labels = ["Non-Diabetic (0)", "Diabetic (1)"]
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="black", alpha=0.9)
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{count} ({count / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Class Distribution of Diabetes Outcome (Cleaned Dataset)", fontsize=13, pad=12)
    ax.set_ylabel("Number of Patients", fontsize=11)
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    p1 = OUTPUT_DIR / "eda_1_class_balance.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    print(f"Saved: {p1}")

    # Plot 2: Missingness Audit
    fig, ax = plt.subplots(figsize=(9, 5))
    missing_pct = (df.drop(columns=["Outcome"]).isna().mean() * 100).sort_values(ascending=True)
    missing_pct.plot(kind="barh", ax=ax, color="#C44E52", edgecolor="black", alpha=0.85)
    for i, val in enumerate(missing_pct.values):
        ax.text(val + 0.6, i, f"{val:.1f}%", va="center", fontsize=10)
    ax.set_title("Missing Value Percentage per Feature (After Recovering Messy Formats)", fontsize=13, pad=12)
    ax.set_xlabel("Missing Values (%)", fontsize=11)
    ax.set_xlim(0, max(missing_pct.values) * 1.18)
    fig.tight_layout()
    p2 = OUTPUT_DIR / "eda_2_missingness.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    print(f"Saved: {p2}")

    # Plot 3: Input Feature Distributions by Outcome
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flatten(), features):
        sns.histplot(
            data=df,
            x=col,
            hue="Outcome",
            hue_order=[0, 1],
            kde=True,
            element="step",
            stat="density",
            common_norm=False,
            palette=["#4C72B0", "#DD8452"],
            ax=ax,
        )
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Input Feature Distributions Stratified by Diabetes Outcome", fontsize=14, y=1.02)
    fig.tight_layout()
    p3 = OUTPUT_DIR / "eda_3_feature_distributions.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p3}")

    # Plot 4: Correlation Matrix Heatmap
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr_matrix = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of Cleaned Features and Target", fontsize=13, pad=12)
    fig.tight_layout()
    p4 = OUTPUT_DIR / "eda_4_correlation_matrix.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    print(f"Saved: {p4}")


# ---------------------------------------------------------------------------
# 3. Model Training, Train-Test Split Comparison & Hyperparameter Tuning
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    """Compute comprehensive binary classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1_Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Log_Loss": log_loss(y_true, y_prob),
    }


def run_split_and_tuning_experiments(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Explore 80/20 and 70/30 splits with GridSearchCV for RF and XGBoost."""
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    split_fractions = [0.20, 0.30]
    results_records = []
    best_artifacts = {}

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rf_param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }

    xgb_param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
    }

    for test_size in split_fractions:
        split_label = f"{int((1 - test_size) * 100)}/{int(test_size * 100)}"
        print(f"\n[ChatGPT Training] Running GridSearchCV for {split_label} split...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )

        # Single-threaded estimators inside parallel GridSearchCV avoid thread contention
        rf_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ])
        rf_grid = GridSearchCV(
            rf_pipe,
            rf_param_grid,
            cv=cv_strategy,
            scoring="f1",
            n_jobs=-1,
            refit=True,
        )
        rf_grid.fit(X_train, y_train)
        rf_pred = rf_grid.predict(X_test)
        rf_prob = rf_grid.predict_proba(X_test)[:, 1]
        rf_metrics = evaluate_predictions(y_test, rf_pred, rf_prob)
        results_records.append({
            "Split": split_label,
            "Model": "Random Forest",
            "CV_Best_F1": rf_grid.best_score_,
            **rf_metrics,
            "Best_Params": str(rf_grid.best_params_),
        })

        xgb_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=1,
            )),
        ])
        xgb_grid = GridSearchCV(
            xgb_pipe,
            xgb_param_grid,
            cv=cv_strategy,
            scoring="f1",
            n_jobs=-1,
            refit=True,
        )
        xgb_grid.fit(X_train, y_train)
        xgb_pred = xgb_grid.predict(X_test)
        xgb_prob = xgb_grid.predict_proba(X_test)[:, 1]
        xgb_metrics = evaluate_predictions(y_test, xgb_pred, xgb_prob)
        results_records.append({
            "Split": split_label,
            "Model": "XGBoost",
            "CV_Best_F1": xgb_grid.best_score_,
            **xgb_metrics,
            "Best_Params": str(xgb_grid.best_params_),
        })

        print(f"=== Results for {split_label} Train-Test Split ===")
        print("Random Forest Best Params:", rf_grid.best_params_)
        print(classification_report(y_test, rf_pred, target_names=["Non-Diabetic", "Diabetic"]))
        print("XGBoost Best Params:", xgb_grid.best_params_)
        print(classification_report(y_test, xgb_pred, target_names=["Non-Diabetic", "Diabetic"]))

        if test_size == 0.20:
            best_artifacts = {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "rf_estimator": rf_grid.best_estimator_,
                "xgb_estimator": xgb_grid.best_estimator_,
                "rf_pred": rf_pred,
                "xgb_pred": xgb_pred,
                "rf_best_params": rf_grid.best_params_,
                "xgb_best_params": xgb_grid.best_params_,
            }

    results_df = pd.DataFrame(results_records)
    results_df.to_csv(OUTPUT_DIR / "model_comparison_metrics.csv", index=False)
    return results_df, best_artifacts


# ---------------------------------------------------------------------------
# 4. Diagnostic & Evaluation Plots
# ---------------------------------------------------------------------------
def plot_split_comparison(results_df: pd.DataFrame) -> None:
    """Plot performance impact across train-test split ratios."""
    melted = results_df.melt(
        id_vars=["Split", "Model"],
        value_vars=["Recall", "F1_Score", "ROC_AUC", "Accuracy"],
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
        palette="Set2",
        height=5,
        aspect=1.1,
    )
    g.set_axis_labels("Evaluation Metric", "Score")
    g.set(ylim=(0, 1.05))
    g.figure.suptitle("Impact of Train-Test Split Ratio on Tuned Model Performance", fontsize=14, y=1.04)
    p = OUTPUT_DIR / "eval_1_split_comparison.png"
    g.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(g.figure)
    print(f"Saved: {p}")


def plot_confusion_matrices(artifacts: dict) -> None:
    """Plot side-by-side confusion matrices for Random Forest and XGBoost (80/20 split)."""
    y_test = artifacts["y_test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, name, preds in [
        (axes[0], "Tuned Random Forest (80/20)", artifacts["rf_pred"]),
        (axes[1], "Tuned XGBoost (80/20)", artifacts["xgb_pred"]),
    ]:
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred: Non-Diabetic", "Pred: Diabetic"],
            yticklabels=["True: Non-Diabetic", "True: Diabetic"],
            cbar=False,
            ax=ax,
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=14, y=1.02)
    fig.tight_layout()
    p = OUTPUT_DIR / "eval_2_confusion_matrices.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p}")


def plot_epoch_convergence(artifacts: dict) -> None:
    """Plot loss & performance metric as a function of training epoch/trees."""
    X_train = artifacts["X_train"]
    X_test = artifacts["X_test"]
    y_train = artifacts["y_train"]
    y_test = artifacts["y_test"]

    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_train)
    X_te_imp = imputer.transform(X_test)

    xgb_params = {
        k.replace("model__", ""): v
        for k, v in artifacts["xgb_best_params"].items()
    }
    xgb_params["n_estimators"] = max(xgb_params.get("n_estimators", 200), 250)
    xgb_epoch_model = XGBClassifier(
        **xgb_params,
        random_state=RANDOM_STATE,
        eval_metric=["logloss", "auc"],
        n_jobs=1,
    )
    xgb_epoch_model.fit(
        X_tr_imp,
        y_train,
        eval_set=[(X_tr_imp, y_train), (X_te_imp, y_test)],
        verbose=False,
    )
    evals = xgb_epoch_model.evals_result()
    epochs = np.arange(1, len(evals["validation_0"]["logloss"]) + 1)

    rf_params = {
        k.replace("model__", ""): v
        for k, v in artifacts["rf_best_params"].items()
        if k != "model__n_estimators"
    }
    tree_counts = [10, 25, 50, 75, 100, 150, 200, 250, 300]
    rf_tr_loss, rf_te_loss, rf_te_auc = [], [], []
    rf_iter_model = RandomForestClassifier(
        **rf_params,
        warm_start=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    for n_trees in tree_counts:
        rf_iter_model.set_params(n_estimators=n_trees)
        rf_iter_model.fit(X_tr_imp, y_train)
        rf_tr_loss.append(log_loss(y_train, rf_iter_model.predict_proba(X_tr_imp)[:, 1]))
        te_prob = rf_iter_model.predict_proba(X_te_imp)[:, 1]
        rf_te_loss.append(log_loss(y_test, te_prob))
        rf_te_auc.append(roc_auc_score(y_test, te_prob))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(epochs, evals["validation_0"]["logloss"], label="Train Log-Loss", lw=2)
    axes[0, 0].plot(epochs, evals["validation_1"]["logloss"], label="Validation Log-Loss", lw=2)
    axes[0, 0].set_title("XGBoost: Log-Loss vs Epoch (Boosting Round)")
    axes[0, 0].set_xlabel("Epoch (Boosting Iteration)")
    axes[0, 0].set_ylabel("Log-Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, evals["validation_0"]["auc"], label="Train ROC-AUC", lw=2)
    axes[0, 1].plot(epochs, evals["validation_1"]["auc"], label="Validation ROC-AUC", lw=2)
    axes[0, 1].set_title("XGBoost: ROC-AUC vs Epoch (Boosting Round)")
    axes[0, 1].set_xlabel("Epoch (Boosting Iteration)")
    axes[0, 1].set_ylabel("ROC-AUC")
    axes[0, 1].legend()

    axes[1, 0].plot(tree_counts, rf_tr_loss, marker="o", label="Train Log-Loss", lw=2)
    axes[1, 0].plot(tree_counts, rf_te_loss, marker="s", label="Validation Log-Loss", lw=2)
    axes[1, 0].set_title("Random Forest: Log-Loss vs Number of Trees")
    axes[1, 0].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 0].set_ylabel("Log-Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(tree_counts, rf_te_auc, marker="s", color="#2ca02c", label="Validation ROC-AUC", lw=2)
    axes[1, 1].set_title("Random Forest: Validation ROC-AUC vs Number of Trees")
    axes[1, 1].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].legend()

    fig.suptitle("Model Convergence & Metric Progression Across Epochs / Ensemble Size", fontsize=14, y=1.01)
    fig.tight_layout()
    p = OUTPUT_DIR / "eval_3_metric_vs_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p}")


def plot_feature_importances(artifacts: dict, feature_names: list[str]) -> None:
    """Compare feature importances from tuned Random Forest and XGBoost."""
    rf_imp = artifacts["rf_estimator"].named_steps["model"].feature_importances_
    xgb_imp = artifacts["xgb_estimator"].named_steps["model"].feature_importances_

    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Random Forest": rf_imp,
        "XGBoost": xgb_imp,
    }).sort_values("XGBoost", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(imp_df))
    height = 0.36
    ax.barh(y_pos - height / 2, imp_df["Random Forest"], height, label="Random Forest", color="#4C72B0")
    ax.barh(y_pos + height / 2, imp_df["XGBoost"], height, label="XGBoost", color="#DD8452")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(imp_df["Feature"])
    ax.set_xlabel("Relative Feature Importance")
    ax.set_title("Feature Importance Comparison (Tuned Random Forest vs XGBoost)", fontsize=13)
    ax.legend()
    fig.tight_layout()
    p = OUTPUT_DIR / "eval_4_feature_importance.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print(f"Saved: {p}")


# ---------------------------------------------------------------------------
# 5. Main Execution Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    print("Running ChatGPT-Assisted ML Pipeline...")
    _, cleaned_df = load_and_clean_dataset(DATA_PATH)
    perform_eda(cleaned_df)
    results_df, artifacts = run_split_and_tuning_experiments(cleaned_df)
    print("\n=== ChatGPT Pipeline Summary Metrics ===")
    print(results_df[["Split", "Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]])

    plot_split_comparison(results_df)
    plot_confusion_matrices(artifacts)
    plot_epoch_convergence(artifacts)
    plot_feature_importances(artifacts, list(artifacts["X_train"].columns))
    print(f"\nAll figures and metrics saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()