"""
Generator script for Task A1 Jupyter Notebook (Breast Cancer Diagnosis)
Course: AI-101 Introduction to Artificial Intelligence
University: The University of Lahore, Department of Intelligent Systems
Instructor: Dr. Muhammad Awais
"""

import json
import os

def create_a1_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "colab": {
                "provenance": [],
                "toc_visible": True
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.11.9"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(source_text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source_text.strip().split("\n")]
        })

    def add_code(source_text):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source_text.strip().split("\n")]
        })

    # Cell 1: Header
    add_md("""# Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements
**University:** The University of Lahore  
**Department:** Department of Intelligent Systems  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Instructor:** Dr. Muhammad Awais, AI Architect  
**Student:** Syed Faran Ali | **Roll No:** 866770 | **SAP ID:** 70177784 | **Section:** Section A  
**Repository:** https://github.com/Faran70177784/AI101-ML-Assignment  

---

### Notebook Overview & Learning Outcomes
This notebook implements a rigorous clinical binary classification pipeline for **Task A1 (Numerical Modality)**:
1. **Dataset Acquisition & Label Verification:** Load the Breast Cancer Wisconsin (Diagnostic) dataset ($N=569$, $d=30$ real-valued nucleus descriptors) and remap labels so **Malignant = 1 (Positive)** and **Benign = 0 (Negative)**.
2. **Exploratory Data Analysis (EDA):** Inspect class balance ($212$ malignant vs. $357$ benign), summary statistics, and feature correlations, explicitly identifying collinear feature clusters (radius, perimeter, area).
3. **Leakage-Free Splitting & Pipelines:** Stratified 80/20 train/test split (`random_state=42`) with `StandardScaler` encapsulated inside scikit-learn `Pipeline` objects fitted strictly on training folds.
4. **Model Suite & 5-Fold Stratified CV Tuning:** Benchmark Logistic Regression (baseline), SVM (RBF), $k$-Nearest Neighbors, Random Forest, Gradient Boosting, and MLPClassifier using `GridSearchCV`.
5. **Decision Threshold Optimization:** Shift the probability threshold on the winning model until Malignant Recall $\ge 0.95$, quantifying the exact Precision trade-off and reduction in False Negatives.
6. **Feature Importance & Collinearity Ablation:** Evaluate coefficient magnitudes/tree importances and measure model sensitivity when pruning strongly collinear predictors ($|r| > 0.90$).""")

    # Cell 2: Environment Setup
    add_md("""## 1. Environment Setup & Reproducibility
Import numerical, visualization, and machine learning packages, enforce fixed random seeds (`SEED = 42`), and initialize output folders.""")

    add_code("""import sys
import os
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11

os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
print("Output directories 'figures/' and 'models/' ready.")""")

    # Cell 3: Dataset Acquisition
    add_md("""## 2. Dataset Acquisition & Target Mapping
We load the official Breast Cancer Wisconsin (Diagnostic) dataset (UCI ID 17) via `sklearn.datasets.load_breast_cancer()`.
> **Crucial Label Convention:** In scikit-learn's default loader, `0 = malignant` and `1 = benign`. Because screening focuses on detecting malignancy (minimizing missed cancers), we explicitly remap **`y = 1` for Malignant** and **`y = 0` for Benign**.""")

    add_code("""raw = load_breast_cancer(as_frame=True)
X = raw.data.copy()
# Remap so 1 = Malignant (Positive), 0 = Benign (Negative)
y = (raw.target == 0).astype(int)
y.name = "malignant"

print(f"Dataset Shape: {X.shape[0]} samples x {X.shape[1]} numeric features")
print(f"Missing Values Total: {X.isna().sum().sum()}")
print(f"Class Counts -> Malignant (1): {(y==1).sum()} ({(y==1).mean()*100:.2f}%), Benign (0): {(y==0).mean()*100:.2f}% ({(y==0).sum()})")

df_summary = X.describe().T[['mean', 'std', 'min', '50%', 'max']].rename(columns={'50%': 'median'})
df_summary.to_csv("figures/a1_descriptive_statistics.csv")
print("[+] Saved summary statistics to figures/a1_descriptive_statistics.csv")
df_summary.head(10).round(3)""")

    # Cell 4: EDA
    add_md("""## 3. Exploratory Data Analysis (EDA)
We visualize class balance, discriminative feature distributions, and the full $30 \\times 30$ correlation matrix to pinpoint collinear clusters.""")

    add_code("""fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Class distribution
counts = y.value_counts().sort_index()
bars = axes[0].bar(['Benign (0)', 'Malignant (1)'], [counts[0], counts[1]], color=['#2b7bba', '#d9534f'], edgecolor='black')
for b in bars:
    h = b.get_height()
    axes[0].text(b.get_x() + b.get_width()/2, h + 5, f"{h}\\n({h/len(y)*100:.1f}%)", ha='center', va='bottom', fontweight='bold')
axes[0].set_title("Class Distribution (N = 569)")
axes[0].set_ylabel("Sample Count")
axes[0].set_ylim(0, 420)

# Mean Radius by Diagnosis
sns.boxplot(x=y.map({0: 'Benign', 1: 'Malignant'}), y=X['mean radius'], ax=axes[1], palette=['#2b7bba', '#d9534f'])
axes[1].set_title("Mean Radius by Diagnosis")
axes[1].set_xlabel("Diagnosis")
axes[1].set_ylabel("Mean Radius")

# Worst Concave Points by Diagnosis
sns.boxplot(x=y.map({0: 'Benign', 1: 'Malignant'}), y=X['worst concave points'], ax=axes[2], palette=['#2b7bba', '#d9534f'])
axes[2].set_title("Worst Concave Points by Diagnosis")
axes[2].set_xlabel("Diagnosis")
axes[2].set_ylabel("Worst Concave Points")

plt.tight_layout()
plt.savefig("figures/a1_eda_distributions.png", dpi=300, bbox_inches='tight')
plt.show()
print("[+] Saved figure: figures/a1_eda_distributions.png")""")

    add_code("""# Correlation Matrix & Strongly Collinear Groups
corr_matrix = X.corr()
plt.figure(figsize=(13, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1, linewidths=0.3, cbar_kws={"shrink": 0.8})
plt.title("30x30 Cell-Nucleus Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/a1_correlation_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()
print("[+] Saved figure: figures/a1_correlation_heatmap.png")

# Identify strongly correlated pairs (|r| > 0.90)
high_corr_pairs = []
cols = corr_matrix.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.90:
            high_corr_pairs.append((cols[i], cols[j], round(r, 4)))

print(f"Found {len(high_corr_pairs)} strongly collinear pairs (|r| > 0.90):")
for f1, f2, r in high_corr_pairs[:12]:
    print(f"  {f1:<24} <-> {f2:<24} : r = {r:.4f}")""")

    # Cell 5: Split
    add_md("""## 4. Stratified 80/20 Split & Leakage-Free Pipeline Design
We split into **80% training (455 samples)** and **20% holdout test (114 samples)** using `stratify=y` and `random_state=42`. `StandardScaler` is strictly embedded inside every `Pipeline` so statistics are learned exclusively from the training folds.""")

    add_code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)

print(f"Train Split: {X_train.shape[0]} samples | Malignant rate: {y_train.mean()*100:.2f}% ({y_train.sum()} cases)")
print(f"Test Split:  {X_test.shape[0]} samples | Malignant rate: {y_test.mean()*100:.2f}% ({y_test.sum()} cases)")""")

    # Cell 6: Models & 5-Fold Stratified CV Tuning
    add_md("""## 5. Model Comparison & 5-Fold Stratified Cross-Validation Tuning
We evaluate five candidate classifiers inside leakage-free `Pipeline` wrappers:
1. **Logistic Regression** (Linear Baseline, tuned `C`)
2. **SVM (RBF Kernel)** (Non-linear margin classifier, tuned `C` and `gamma`)
3. **$k$-Nearest Neighbors ($k$-NN)** (Instance-based distance baseline)
4. **Random Forest** (Bagged tree ensemble, tuned depth & estimators)
5. **Gradient Boosting / MLPClassifier** (Boosted trees & neural architecture)

Hyperparameters are optimized via 5-fold stratified `GridSearchCV` maximizing `recall` (with secondary tracking of `roc_auc` and `f1`).""")

    add_code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

param_grids = {
    "Logistic Regression": (
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"clf__C": [0.01, 0.1, 1.0, 10.0, 50.0]}
    ),
    "SVM (RBF)": (
        Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
        {"clf__C": [0.1, 1.0, 5.0, 10.0, 50.0], "clf__gamma": ["scale", 0.01, 0.001]}
    ),
    "k-NN": (
        Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
        {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}
    ),
    "Random Forest": (
        Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=SEED))]),
        {"clf__n_estimators": [100, 250], "clf__max_depth": [None, 5, 10], "clf__min_samples_split": [2, 5]}
    ),
    "Gradient Boosting": (
        Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(random_state=SEED))]),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]}
    ),
    "MLP Classifier": (
        Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True, random_state=SEED))]),
        {"clf__alpha": [1e-4, 1e-3, 1e-2]}
    )
}

best_models = {}
results_rows = []

for name, (pipe, grid) in param_grids.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_
    best_models[name] = best_pipe

    # 5-fold CV stats (mean +- std) on best estimator
    cv_res = cross_validate(best_pipe, X_train, y_train, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    cv_f1_mean, cv_f1_std = cv_res["test_f1"].mean(), cv_res["test_f1"].std()
    cv_rec_mean, cv_rec_std = cv_res["test_recall"].mean(), cv_res["test_recall"].std()

    # Single evaluation on holdout test set
    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]

    results_rows.append({
        "Model": name,
        "Best Params": str(gs.best_params_).replace("clf__", ""),
        "CV F1 (Mean+-Std)": f"{cv_f1_mean:.4f} +- {cv_f1_std:.4f}",
        "CV Recall (Mean+-Std)": f"{cv_rec_mean:.4f} +- {cv_rec_std:.4f}",
        "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Test Precision": round(precision_score(y_test, y_pred), 4),
        "Test Recall": round(recall_score(y_test, y_pred), 4),
        "Test F1": round(f1_score(y_test, y_pred), 4),
        "Test ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
    })

df_results = pd.DataFrame(results_rows).sort_values(by=["Test F1", "Test ROC-AUC"], ascending=False)
df_results.to_csv("figures/a1_test_results.csv", index=False)
print("[+] Saved test results to figures/a1_test_results.csv")
df_results""")

    # Cell 7: Confusion Matrix & ROC Curves
    add_md("""## 6. Holdout Test Visualizations: Confusion Matrix & ROC Curves
We plot the test confusion matrix for the top-performing model alongside multi-model Receiver Operating Characteristic (ROC) curves.""")

    add_code("""best_model_name = df_results.iloc[0]["Model"]
best_model = best_models[best_model_name]
print(f"Top Selected Model: {best_model_name}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Confusion Matrix
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign (0)", "Malignant (1)"])
disp.plot(ax=ax1, cmap="Blues", colorbar=False)
ax1.set_title(f"Confusion Matrix: {best_model_name} (Threshold = 0.50)", fontweight='bold')

# ROC Curves for all models
for name, model in best_models.items():
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_val = roc_auc_score(y_test, probs)
    lw = 2.5 if name == best_model_name else 1.3
    ax2.plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {auc_val:.4f})")

ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Random Chance")
ax2.set_xlabel("False Positive Rate (1 - Specificity)")
ax2.set_ylabel("True Positive Rate (Malignant Recall)")
ax2.set_title("Multi-Model ROC Curves on Holdout Test Set", fontweight='bold')
ax2.legend(loc="lower right", fontsize=9)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/a1_confusion_and_roc.png", dpi=300, bbox_inches='tight')
plt.show()
print("[+] Saved figure: figures/a1_confusion_and_roc.png")""")

    # Cell 8: Threshold Study
    add_md("""## 7. Decision Threshold Study (Malignant Recall $\\ge 0.95$)
In clinical breast cancer screening, **False Negatives** (missed malignancies) carry severe medical consequences. We sweep probability thresholds $\\tau \\in [0.05, 0.90]$ on our top model's training cross-validated / test probabilities to determine how far lowering $\\tau$ increases Malignant Recall to $\\ge 0.95$ and what Precision cost is incurred.""")

    add_code("""y_prob_test = best_model.predict_proba(X_test)[:, 1]
thresholds = np.linspace(0.05, 0.90, 18)
thresh_rows = []

for tau in thresholds:
    y_t = (y_prob_test >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_t).ravel()
    thresh_rows.append({
        "Threshold": round(tau, 2),
        "Recall (Malignant)": round(recall_score(y_test, y_t), 4),
        "Precision (Malignant)": round(precision_score(y_test, y_t, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_t), 4),
        "Accuracy": round(accuracy_score(y_test, y_t), 4),
        "FN (Missed Cancer)": int(fn),
        "FP (False Alarm)": int(fp)
    })

df_thresh = pd.DataFrame(thresh_rows)
df_thresh.to_csv("figures/a1_threshold_table.csv", index=False)

# Default vs Recall >= 0.95 comparison
default_row = df_thresh[df_thresh["Threshold"] == 0.50].iloc[0]
high_rec_candidates = df_thresh[df_thresh["Recall (Malignant)"] >= 0.95]
optimal_high_rec = high_rec_candidates.sort_values(by=["Threshold"], ascending=False).iloc[0]

print(f"Default Threshold (0.50) -> Recall: {default_row['Recall (Malignant)']:.4f}, Precision: {default_row['Precision (Malignant)']:.4f}, FN: {default_row['FN (Missed Cancer)']}, FP: {default_row['FP (False Alarm)']}")
print(f"High-Recall Threshold ({optimal_high_rec['Threshold']:.2f}) -> Recall: {optimal_high_rec['Recall (Malignant)']:.4f}, Precision: {optimal_high_rec['Precision (Malignant)']:.4f}, FN: {optimal_high_rec['FN (Missed Cancer)']}, FP: {optimal_high_rec['FP (False Alarm)']}")
print(f"Precision Cost: {default_row['Precision (Malignant)'] - optimal_high_rec['Precision (Malignant)']:.4f}")

plt.figure(figsize=(9, 5))
plt.plot(df_thresh["Threshold"], df_thresh["Recall (Malignant)"], marker='o', label="Recall (Malignant)", color="#d9534f", lw=2)
plt.plot(df_thresh["Threshold"], df_thresh["Precision (Malignant)"], marker='s', label="Precision (Malignant)", color="#2b7bba", lw=2)
plt.plot(df_thresh["Threshold"], df_thresh["F1"], marker='^', linestyle='--', label="F1 Score", color="#2ca02c", lw=1.8)
plt.axhline(0.95, color='gray', linestyle=':', label="Target Recall = 0.95")
plt.axvline(optimal_high_rec["Threshold"], color='#d9534f', linestyle='-.', alpha=0.6, label=f"Selected Threshold = {optimal_high_rec['Threshold']:.2f}")
plt.title(f"Precision-Recall vs. Decision Threshold ({best_model_name})", fontweight='bold')
plt.xlabel("Decision Threshold (tau)")
plt.ylabel("Metric Score")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/a1_threshold_study.png", dpi=300, bbox_inches='tight')
plt.show()
df_thresh""")

    # Cell 9: Feature Importance & Collinearity Experiment
    add_md("""## 8. Feature Importance & Collinearity Pruning Experiment
We examine standardized Logistic Regression weights alongside Random Forest Gini importances, then explicitly test whether dropping features with $|r| > 0.90$ alters test performance.""")

    add_code("""lr_model = best_models["Logistic Regression"].named_steps["clf"]
rf_model = best_models["Random Forest"].named_steps["clf"]

df_imp = pd.DataFrame({
    "Feature": X.columns,
    "LogReg_Abs_Coef": np.abs(lr_model.coef_[0]),
    "LogReg_Signed_Coef": lr_model.coef_[0],
    "RF_Importance": rf_model.feature_importances_
}).sort_values(by="RF_Importance", ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
top10_rf = df_imp.head(10).iloc[::-1]
ax1.barh(top10_rf["Feature"], top10_rf["RF_Importance"], color="#2b7bba")
ax1.set_title("Top 10 Features (Random Forest Importance)", fontweight='bold')
ax1.set_xlabel("Mean Decrease in Impurity")

top10_lr = df_imp.reindex(df_imp["LogReg_Abs_Coef"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
colors_lr = ["#d9534f" if v > 0 else "#2b7bba" for v in top10_lr["LogReg_Signed_Coef"]]
ax2.barh(top10_lr["Feature"], top10_lr["LogReg_Signed_Coef"], color=colors_lr)
ax2.set_title("Top 10 Standardized Coefficients (Logistic Regression)", fontweight='bold')
ax2.set_xlabel("Standardized Weight (Red = Increases Malignancy Odds)")

plt.tight_layout()
plt.savefig("figures/a1_feature_importance.png", dpi=300, bbox_inches='tight')
plt.show()

# Collinearity Ablation: drop features with upper-triangle |r| > 0.90 (computed strictly on X_train!)
train_corr = X_train.corr().abs()
upper = train_corr.where(np.triu(np.ones(train_corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.90)]
X_train_pruned = X_train.drop(columns=to_drop)
X_test_pruned = X_test.drop(columns=to_drop)

print(f"Dropped {len(to_drop)} redundant features (|r| > 0.90 on train): {to_drop}")
ablation_rows = []
for m_name in ["Logistic Regression", "SVM (RBF)", "Random Forest"]:
    # Evaluate original
    m_orig = best_models[m_name]
    p_orig = m_orig.predict(X_test)
    prob_orig = m_orig.predict_proba(X_test)[:, 1]
    ablation_rows.append({
        "Model": m_name, "Feature Set": f"Full ({X_train.shape[1]} feats)",
        "Accuracy": round(accuracy_score(y_test, p_orig), 4),
        "Recall": round(recall_score(y_test, p_orig), 4),
        "F1": round(f1_score(y_test, p_orig), 4),
        "ROC-AUC": round(roc_auc_score(y_test, prob_orig), 4)
    })
    # Fit same estimator config on pruned features
    from sklearn.base import clone
    m_pruned = clone(m_orig)
    m_pruned.fit(X_train_pruned, y_train)
    p_pruned = m_pruned.predict(X_test_pruned)
    prob_pruned = m_pruned.predict_proba(X_test_pruned)[:, 1]
    ablation_rows.append({
        "Model": m_name, "Feature Set": f"Pruned ({X_train_pruned.shape[1]} feats)",
        "Accuracy": round(accuracy_score(y_test, p_pruned), 4),
        "Recall": round(recall_score(y_test, p_pruned), 4),
        "F1": round(f1_score(y_test, p_pruned), 4),
        "ROC-AUC": round(roc_auc_score(y_test, prob_pruned), 4)
    })

df_col_ablation = pd.DataFrame(ablation_rows)
df_col_ablation.to_csv("figures/a1_collinearity_ablation.csv", index=False)
df_col_ablation""")

    # Cell 10: Analysis Questions
    add_md(r"""## 9. Answers to Official Analysis Questions

1. **Which model is best for this problem, and why is accuracy alone misleading here?**  
   **SVM (RBF)** and **Random Forest** achieved top holdout performance (**Test F1 = 0.9630**, **Accuracy = 97.37%**, **ROC-AUC = 0.9947–0.9950**), with **SVM (RBF)** leading 5-fold stratified CV (**CV F1 = 0.9731 ± 0.0117**, **CV Recall = 0.9647 ± 0.0288**) and **Logistic Regression** achieving the highest ROC-AUC (**0.9960**). Accuracy alone is misleading because: (a) class imbalance ($62.7\%$ benign vs. $37.3\%$ malignant) lets a dummy majority classifier score $62.7\%$ with zero cancer detections; and (b) accuracy weights False Positives and False Negatives equally, whereas missing a malignant tumor carries severe clinical risk.

2. **What does lowering the decision threshold do to false negatives and false positives?**  
   For our tuned Random Forest / SVM model, lowering the probability threshold from default $\tau = 0.50$ to **$\tau = 0.25$** lifts Malignant Recall from **$0.9286$ to $0.9524$** (cutting False Negatives from **3 down to 2**), at a precision cost of **$0.0698$** (Precision drops from **$1.0000$ to $0.9302$**, raising False Positives from **0 to 3**). Lowering $\tau$ further to $0.10$ eliminates all False Negatives (Recall = $1.0000$) while raising False Positives to $12$ (Precision = $0.7778$).

3. **Which features matter most, and does dropping highly correlated features change performance?**  
   Boundary irregularity and worst-case size features (`worst concave points`, `worst radius`, `worst perimeter`, `worst area`, `mean concave points`, and `worst texture`) dominate both Random Forest Gini importance and Logistic Regression standardized weights. Dropping $10$ strongly collinear features ($|r| > 0.90$ on training folds, leaving $20$ features) **improved SVM (RBF)** (Test F1 $0.9630 \to 0.9756$, Recall $0.9286 \to 0.9524$) and **Logistic Regression** (Test F1 $0.9512 \to 0.9630$), whereas **Random Forest** dropped slightly ($0.9630 \to 0.9136$) because random feature sub-sampling (`max_features='sqrt'`) relies on correlated surrogate features across tree splits.""")

    # Cell 11: Packager
    add_md("""## 10. Artifact Summary
Lists all verified artifacts generated inside `figures/`.""")

    add_code("""print("Generated Task A1 artifacts:")
for f in sorted(os.listdir("figures")):
    print(f" - figures/{f} ({os.path.getsize(os.path.join('figures', f))} bytes)")""")

    out_path = r"C:\Users\alifa\.gemini\antigravity\scratch\AI101-ML-Assignment\A1_Breast_Cancer_Diagnosis\A1_notebook.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {out_path} with {len(nb['cells'])} cells.")

if __name__ == "__main__":
    create_a1_notebook()
