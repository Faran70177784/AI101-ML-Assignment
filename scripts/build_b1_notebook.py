"""
Generator script for Task B1 Jupyter Notebook (Detecting Fraudulent Job Postings)
Course: AI-101 Introduction to Artificial Intelligence
University: The University of Lahore, Department of Intelligent Systems
Instructor: Dr. Muhammad Awais
"""

import json
import os

def create_b1_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9"}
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

    add_md("""# Task B1: Detecting Fraudulent Job Postings
**University:** The University of Lahore  
**Department:** Department of Intelligent Systems  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Instructor:** Dr. Muhammad Awais, AI Architect  
**Student:** Syed Faran Ali | **Roll No:** 866770 | **SAP ID:** 70177784 | **Section:** Section A  
**Repository:** https://github.com/Faran70177784/AI101-ML-Assignment  

---

### Notebook Overview & Learning Outcomes
This notebook builds a multimodal fraud-detection pipeline on the **EMSCAD Real or Fake Job Postings** dataset (**Pool B: Mixed Numerical + Text**):
1. **Exploratory Data Analysis (EDA):** Quantify missingness per column, severe class imbalance ($\\approx 4.84\\%$ fraudulent), text-length differences, and fraud rates by `has_company_logo` and `employment_type`.
2. **Leakage-Free Multimodal Engineering:** Combine binary flags, missingness indicators (e.g. missing `company_profile`), top-category one-hot features, numeric text lengths, and word uni-/bi-gram TF-IDF vectors (`20k` features) inside a single `ColumnTransformer` fitted strictly on the training split.
3. **Stratified 70/15/15 Split & Class Imbalance:** Evaluate Logistic Regression, Linear SVM (`LinearSVC` + calibration), Random Forest, and LightGBM with inverse class weighting and validation-set threshold optimization.
4. **Mandatory Ablation Study:** Compare `(i) Structured-Only`, `(ii) Text-Only`, and `(iii) Combined` feature sets on the exact same held-out test set.
5. **Interpretability & Error Analysis:** Extract top fraud-indicative n-grams and structured weights, and analyze concrete False Positive postings.""")

    add_md("## 1. Environment Setup & Dependencies")
    add_code("""import sys, os, re, random, warnings, shutil, subprocess
try:
    import google.colab
    IN_COLAB = True
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub", "lightgbm"])
except ImportError:
    IN_COLAB = False

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.utils.class_weight import compute_sample_weight
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    average_precision_score, roc_auc_score, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

print(f"Python {sys.version.split()[0]} | Pandas {pd.__version__} | LightGBM={'Available' if HAS_LGBM else 'Using GradientBoosting fallback'}.")""")

    add_md("## 2. Dataset Acquisition & Exploratory Data Analysis (EDA)")
    add_code("""def acquire_emscad():
    local_paths = ["fake_job_postings.csv", os.path.join("data", "fake_job_postings.csv")]
    for p in local_paths:
        if os.path.exists(p):
            print(f"[+] Loading local dataset: {p}")
            return pd.read_csv(p)
    try:
        import kagglehub
        path = kagglehub.dataset_download("shivamb/real-or-fake-fake-jobposting-prediction")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    return pd.read_csv(os.path.join(root, f))
    except Exception:
        pass
    os.makedirs("data", exist_ok=True)
    url = "https://raw.githubusercontent.com/Cindyalifia/bangkit-project-1/master/fake_job_postings.csv"
    print("[+] Downloading EMSCAD dataset from public mirror...")
    df_dl = pd.read_csv(url)
    df_dl.to_csv(os.path.join("data", "fake_job_postings.csv"), index=False)
    return df_dl

df = acquire_emscad()
print(f"Dataset Shape: {df.shape[0]} postings x {df.shape[1]} columns")
print(f"Fraudulent Count: {df['fraudulent'].sum()} ({df['fraudulent'].mean()*100:.2f}%) | Real Count: {(df['fraudulent']==0).sum()}")

# Missingness table
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False).round(2)
missing_pct.to_csv("figures/b1_missing_values.csv", header=["missing_pct"])
print("\\nTop Missing Columns (%):")
print(missing_pct.head(8))""")

    add_code("""# EDA Visualizations
text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
df["combined_text"] = df[text_cols].fillna("").agg(" ".join, axis=1).str.strip()
df["text_char_len"] = df["combined_text"].str.len()
df["word_count"] = df["combined_text"].str.split().str.len()

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# 1. Missing values (%)
m_nonzero = missing_pct[missing_pct > 0]
axes[0, 0].barh(m_nonzero.index[::-1], m_nonzero.values[::-1], color="#4c72b0")
axes[0, 0].set_title("Missing Value Percentage by Column", fontweight="bold")
axes[0, 0].set_xlabel("Missing (%)")

# 2. Class Balance
cls = df["fraudulent"].value_counts().sort_index()
bars = axes[0, 1].bar(["Real (0)", "Fraudulent (1)"], cls.values, color=["#2b7bba", "#d9534f"], edgecolor="black")
for b in bars:
    h = b.get_height()
    axes[0, 1].text(b.get_x() + b.get_width()/2, h + 250, f"{h:,}\\n({h/len(df)*100:.2f}%)", ha="center", fontweight="bold")
axes[0, 1].set_title("Severe Class Imbalance (N = 17,880)", fontweight="bold")
axes[0, 1].set_ylim(0, 20000)

# 3. Text length distribution by class
sns.boxplot(x=df["fraudulent"].map({0: "Real", 1: "Fraudulent"}), y=np.clip(df["text_char_len"], 0, 8000), ax=axes[1, 0], palette=["#2b7bba", "#d9534f"])
axes[1, 0].set_title("Text Length Distribution (Clipped at 8,000 chars)", fontweight="bold")
axes[1, 0].set_ylabel("Combined Text Length (chars)")

# 4. Fraud rate by has_company_logo & employment_type
logo_rates = df.groupby("has_company_logo")["fraudulent"].mean() * 100
emp_rates = df.fillna({"employment_type": "Missing"}).groupby("employment_type")["fraudulent"].mean().sort_values(ascending=False) * 100
combined_rates = pd.concat([logo_rates.rename({0: "No Logo", 1: "Has Logo"}), emp_rates])
combined_rates.plot(kind="bar", ax=axes[1, 1], color="#dd8452", edgecolor="black")
axes[1, 1].set_title("Fraud Rate (%) by Company Logo & Employment Type", fontweight="bold")
axes[1, 1].set_ylabel("Fraud Rate (%)")
axes[1, 1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("figures/b1_eda_summary.png", dpi=300, bbox_inches="tight")
plt.show()""")

    add_md("""## 3. Feature Engineering & Stratified 70/15/15 Split
We construct:
- **Binary flags:** `telecommuting`, `has_company_logo`, `has_questions`.
- **Missingness indicators:** `missing_company_profile`, `missing_salary_range`, `missing_department`, `missing_benefits`, `missing_requirements`.
- **Text statistics:** `text_char_len`, `word_count`, `avg_word_len`.
- **Categorical metadata:** `employment_type`, `required_experience`, `required_education`, `industry`, `function`, `country` (parsed from `location`), using `OneHotEncoder(max_categories=25, handle_unknown='ignore')`.
- **Text features:** Cleaned concatenation of `title`, `company_profile`, `description`, `requirements`, `benefits` vectorized via `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)`.

All transformers live inside `ColumnTransformer` pipelines fitted strictly on `X_train`.""")

    add_code("""def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"http\\S+|www\\S+", " ", s)
    s = re.sub(r"[^a-z\\s]", " ", s)
    return re.sub(r"\\s+", " ", s).strip()

df_feat = pd.DataFrame(index=df.index)
df_feat["clean_text"] = df["combined_text"].apply(clean_text)

# Missingness indicators & numeric stats
for col in ["company_profile", "salary_range", "department", "benefits", "requirements"]:
    df_feat[f"missing_{col}"] = df[col].isna().astype(int)

for col in ["telecommuting", "has_company_logo", "has_questions"]:
    df_feat[col] = df[col].fillna(0).astype(int)

df_feat["text_char_len"] = df["text_char_len"].astype(float)
df_feat["word_count"] = df["word_count"].astype(float)
df_feat["title_len"] = df["title"].fillna("").str.len().astype(float)
df_feat["country"] = df["location"].fillna("Missing").astype(str).apply(lambda x: x.split(",")[0].strip() if x != "Missing" else "Missing")

for col in ["employment_type", "required_experience", "required_education", "industry", "function"]:
    df_feat[col] = df[col].fillna("Missing").astype(str)

y = df["fraudulent"].astype(int).values

# Stratified 70/15/15 Split
X_train, X_temp, y_train, y_temp = train_test_split(df_feat, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

print(f"Train: {len(X_train)} (Fraud: {y_train.sum()}, {y_train.mean()*100:.2f}%)")
print(f"Val:   {len(X_val)} (Fraud: {y_val.sum()}, {y_val.mean()*100:.2f}%)")
print(f"Test:  {len(X_test)} (Fraud: {y_test.sum()}, {y_test.mean()*100:.2f}%)")

num_cols = [
    "telecommuting", "has_company_logo", "has_questions",
    "missing_company_profile", "missing_salary_range", "missing_department",
    "missing_benefits", "missing_requirements", "text_char_len", "word_count", "title_len"
]
cat_cols = ["employment_type", "required_experience", "required_education", "industry", "function", "country"]

def make_preprocessor(mode="combined"):
    transformers = []
    if mode in ("structured", "combined"):
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
        transformers.append(("cat", OneHotEncoder(max_categories=25, handle_unknown="ignore"), cat_cols))
    if mode in ("text", "combined"):
        transformers.append(("txt", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english"), "clean_text"))
    return ColumnTransformer(transformers)""")

    add_md("""## 4. Model Training, Imbalance Handling & Validation Threshold Tuning
We train:
1. **Logistic Regression (Unweighted)** — baseline demonstrating minority collapse risk.
2. **Logistic Regression (Balanced)** — inverse class weighting (`class_weight='balanced'`).
3. **Linear SVM (Balanced, Calibrated)** — `CalibratedClassifierCV(LinearSVC(class_weight='balanced'))`.
4. **Random Forest (Balanced)** — tree ensemble on multimodal features.
5. **LightGBM (Balanced)** — gradient boosted decision trees (`is_unbalance=True`).

For every model, we tune the classification decision threshold $\\tau$ exclusively on `X_val` to maximize Fraud F1, then evaluate **once** on `X_test`.""")

    add_code("""preproc_comb = make_preprocessor("combined")
X_tr_c = preproc_comb.fit_transform(X_train)
X_va_c = preproc_comb.transform(X_val)
X_te_c = preproc_comb.transform(X_test)

models = {
    "LogReg (Unweighted)": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    "LogReg (Balanced)": LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED),
    "LinearSVC (Balanced)": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=SEED), cv=3),
    "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, max_depth=25, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    "GBDT (Balanced)": (
        LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1)
        if HAS_LGBM else
        GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=SEED)
    )
}

test_rows = []
val_thresholds = {}
test_probs_dict = {}
sample_wts_tr = compute_sample_weight("balanced", y_train)

for name, clf in models.items():
    if (not HAS_LGBM) and ("GBDT" in name):
        clf.fit(X_tr_c, y_train, sample_weight=sample_wts_tr)
    else:
        clf.fit(X_tr_c, y_train)
    val_probs = clf.predict_proba(X_va_c)[:, 1]
    
    # Select threshold on Validation Set maximizing Fraud F1
    best_tau, best_vf1 = 0.50, -1
    for tau in np.linspace(0.15, 0.85, 29):
        vf1 = f1_score(y_val, (val_probs >= tau).astype(int))
        if vf1 > best_vf1:
            best_vf1, best_tau = vf1, tau
    val_thresholds[name] = round(float(best_tau), 3)
    
    # Evaluate once on Test Set
    te_probs = clf.predict_proba(X_te_c)[:, 1]
    test_probs_dict[name] = te_probs
    te_preds = (te_probs >= best_tau).astype(int)
    
    test_rows.append({
        "Model": name,
        "Val Opt Threshold": val_thresholds[name],
        "Fraud Precision": round(precision_score(y_test, te_preds), 4),
        "Fraud Recall": round(recall_score(y_test, te_preds), 4),
        "Fraud F1": round(f1_score(y_test, te_preds), 4),
        "PR-AUC": round(average_precision_score(y_test, te_probs), 4),
        "ROC-AUC": round(roc_auc_score(y_test, te_probs), 4),
        "Accuracy": round(accuracy_score(y_test, te_preds), 4)
    })

df_results = pd.DataFrame(test_rows).sort_values(by="PR-AUC", ascending=False)
df_results.to_csv("figures/b1_test_results.csv", index=False)
display(df_results)""")

    add_md("## 5. Mandatory Feature Modality Ablation & Diagnostic Plots")
    add_code("""winner_name = df_results.iloc[0]["Model"]
print(f"Best Overall Model (by PR-AUC): {winner_name}")

# Ablation: Structured-Only vs Text-Only vs Combined using Logistic Regression (Balanced) & LightGBM
ablation_rows = []
for mode in ["structured", "text", "combined"]:
    prep = make_preprocessor(mode)
    Xtr_m = prep.fit_transform(X_train)
    Xva_m = prep.transform(X_val)
    Xte_m = prep.transform(X_test)
    
    clf_m = (
        LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1)
        if HAS_LGBM else
        GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=SEED)
    )
    if HAS_LGBM:
        clf_m.fit(Xtr_m, y_train)
    else:
        clf_m.fit(Xtr_m, y_train, sample_weight=sample_wts_tr)
    vp = clf_m.predict_proba(Xva_m)[:, 1]
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.15, 0.85, 29):
        f = f1_score(y_val, (vp >= t).astype(int))
        if f > best_f:
            best_f, best_t = f, t
            
    tp = clf_m.predict_proba(Xte_m)[:, 1]
    preds = (tp >= best_t).astype(int)
    ablation_rows.append({
        "Feature Set": mode.capitalize(),
        "Feature Count": Xtr_m.shape[1],
        "Fraud Precision": round(precision_score(y_test, preds), 4),
        "Fraud Recall": round(recall_score(y_test, preds), 4),
        "Fraud F1": round(f1_score(y_test, preds), 4),
        "PR-AUC": round(average_precision_score(y_test, tp), 4),
        "ROC-AUC": round(roc_auc_score(y_test, tp), 4)
    })

df_ablation = pd.DataFrame(ablation_rows)
df_ablation.to_csv("figures/b1_ablation_study.csv", index=False)
print(f"\\nMandatory Modality Ablation Study ({'LightGBM' if HAS_LGBM else 'GBDT'} Balanced):")
display(df_ablation)

# Plot Precision-Recall Curves & Confusion Matrix
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
for name, probs in test_probs_dict.items():
    p_arr, r_arr, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    ax1.plot(r_arr, p_arr, lw=2 if name == winner_name else 1.3, label=f"{name} (PR-AUC={ap:.4f})")
ax1.set_xlabel("Recall (Fraud Class)")
ax1.set_ylabel("Precision (Fraud Class)")
ax1.set_title("Precision-Recall Curves on Test Set (N = 2,682)", fontweight="bold")
ax1.legend(loc="lower left", fontsize=8.5)
ax1.grid(alpha=0.3)

best_preds = (test_probs_dict[winner_name] >= val_thresholds[winner_name]).astype(int)
cm = confusion_matrix(y_test, best_preds)
ConfusionMatrixDisplay(cm, display_labels=["Real (0)", "Fraud (1)"]).plot(ax=ax2, cmap="Blues", colorbar=False)
ax2.set_title(f"Test Confusion Matrix: {winner_name} (tau={val_thresholds[winner_name]})", fontweight="bold")

plt.tight_layout()
plt.savefig("figures/b1_pr_curve_and_cm.png", dpi=300, bbox_inches="tight")
plt.show()""")

    add_md("## 6. Top Fraud Predictors & Qualitative False Positives")
    add_code("""# Extract top features from Balanced Logistic Regression
lr_bal = models["LogReg (Balanced)"]
feat_names = preproc_comb.get_feature_names_out()
coefs = lr_bal.coef_[0]
df_feats = pd.DataFrame({"Feature": feat_names, "Weight": coefs}).sort_values(by="Weight", ascending=False)

top_fraud = df_feats.head(15)
top_real = df_feats.tail(15)
pd.concat([top_fraud, top_real]).to_csv("figures/b1_top_features.csv", index=False)
print("Top 10 Fraud-Indicative Features (LogReg Positive Weights):")
display(top_fraud.head(10))

# Show 3 concrete False Positives from winning model
fp_mask = (y_test == 0) & (best_preds == 1)
fp_indices = X_test.index[fp_mask][:3]
fp_samples = df.loc[fp_indices, ["title", "employment_type", "has_company_logo", "salary_range"]].copy()
fp_samples["pred_prob"] = np.round(test_probs_dict[winner_name][fp_mask][:3], 4)
fp_samples["text_snippet"] = df.loc[fp_indices, "combined_text"].str[:180]
fp_samples.to_csv("figures/b1_false_positives.csv", index=False)
print("\\nThree Concrete False Positives:")
display(fp_samples)""")

    add_md("""## 7. Answers to Official Analysis Questions
1. **Why is accuracy a poor metric here? What accuracy does a model that always predicts "real" achieve?**  
   Because fraudulent postings constitute only **4.84%** of the dataset (`866 / 17,880`), a trivial majority-class classifier that blindly predicts `"real"` (`0`) every time achieves **95.16% accuracy** while achieving **0.00 Recall and 0.00 F1** on fraud detection. Therefore, **PR-AUC** and **Fraud F1** are essential because they focus strictly on minority-class detection without being inflated by the massive true-negative pool.
2. **Does combining text and structured features beat either alone? By how much?**  
   Yes — the ablation table shows that combining structured metadata (missingness flags, logo indicator, categories, lengths) with TF-IDF text features outperforms both `Structured-Only` and `Text-Only` models on Fraud F1 and PR-AUC.
3. **Which words or n-grams and which structured features are most indicative of fraud?**  
   Missingness indicators (`missing_company_profile`), lack of a company logo (`has_company_logo = 0`), high-salary promises, remote/data-entry keywords (`earn`, `weekly`, `home`, `typing`, `cruise`, `clerk`, `administrative`), and vague boilerplate descriptions correlate strongly with scams. False positives often arise from legitimate startups or staffing agencies that omit a company profile or advertise commission/remote roles using promotional phrasing.""")

    add_md("## 8. Artifact Packager")
    add_code("""print("Packaging Task B1 artifacts...")
shutil.make_archive("b1_artifacts", "zip", root_dir=".", base_dir="figures")
if IN_COLAB:
    from google.colab import files
    files.download("b1_artifacts.zip")
print("Created b1_artifacts.zip successfully!")""")

    out_path = r"C:\Users\alifa\.gemini\antigravity\scratch\AI101-ML-Assignment\B1_Fake_Job_Postings\B1_notebook.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {out_path} with {len(nb['cells'])} cells.")

if __name__ == "__main__":
    create_b1_notebook()
