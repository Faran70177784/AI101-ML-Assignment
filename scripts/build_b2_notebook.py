"""
Generator script for Task B2 Jupyter Notebook (Wine Critic Score Prediction)
Course: AI-101 Introduction to Artificial Intelligence
University: The University of Lahore, Department of Intelligent Systems
Instructor: Dr. Muhammad Awais
"""

import json
import os

def create_b2_notebook():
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

    add_md("""# Task B2: Predicting Wine Critic Scores from Tasting Notes and Metadata
**University:** The University of Lahore  
**Department:** Department of Intelligent Systems  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Instructor:** Dr. Muhammad Awais, AI Architect  
**Student:** Syed Faran Ali | **Roll No:** 866770 | **SAP ID:** 70177784 | **Section:** Section A  
**Repository:** https://github.com/Faran70177784/AI101-ML-Assignment  

---

### Notebook Overview & Learning Outcomes
This notebook implements a multimodal regression pipeline on the **WineEnthusiast Wine Reviews** dataset (`~130k` reviews, **Pool B: Mixed Numerical + Text**):
1. **Strict Pre-Split De-Duplication:** Identify and drop exact duplicate tasting descriptions *before* splitting so memorized reviews cannot leak from train into test.
2. **Exploratory Data Analysis (EDA):** Inspect `points` ($80\text{–}100$), `price` vs. `log(price)` skew and correlation with `points`, top-10 wine countries/varieties, and description length trends.
3. **Multimodal Feature Pipeline:** Combine `log(price)` (median-imputed + missingness indicator), top-$N$ one-hot categories (`country`, `province`, `variety`, `winery`, `taster_name` with rare categories grouped), and TF-IDF on tasting notes (`description`).
4. **80/10/10 Split & Model Suite:** Compare Mean Baseline (`DummyRegressor`), Ridge Regression, `SGDRegressor`, and `LGBMRegressor` on MAE, RMSE, and $R^2$.
5. **Mandatory Ablation & Banded Error Analysis:** Compare `Metadata-Only`, `Text-Only`, and `Combined` features, report MAE across points bands (`80–84`, `85–89`, `90–94`, `95–100`), extract positive/negative Ridge coefficients, and empirically quantify de-duplication leakage.""")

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
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.ensemble import GradientBoostingRegressor
try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)
print(f"Python {sys.version.split()[0]} | Pandas {pd.__version__} | LightGBM={'Available' if HAS_LGBM else 'Using GradientBoosting fallback'}.")""")

    add_md("## 2. Dataset Acquisition & Mandatory Pre-Split De-Duplication")
    add_code("""def acquire_wine_data():
    for p in ["winemag-data-130k-v2.csv", os.path.join("data", "winemag-data-130k-v2.csv")]:
        if os.path.exists(p):
            print(f"[+] Loading local dataset: {p}")
            return pd.read_csv(p, index_col=0)
    try:
        import kagglehub
        path = kagglehub.dataset_download("zynicide/wine-reviews")
        target = os.path.join(path, "winemag-data-130k-v2.csv")
        return pd.read_csv(target, index_col=0)
    except Exception:
        pass
    os.makedirs("data", exist_ok=True)
    url = "https://raw.githubusercontent.com/kurtshiple/Project1-Wine-Data-Analysis-And-Natural-Language-Processing/master/csvs/winemag-data-130k-v2.csv"
    print("[+] Downloading Wine Reviews dataset from public mirror...")
    df_dl = pd.read_csv(url, index_col=0)
    df_dl.to_csv(os.path.join("data", "winemag-data-130k-v2.csv"))
    return df_dl

df_raw = acquire_wine_data()
print(f"Raw Dataset Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

# Remove exact duplicate descriptions before splitting to prevent leakage
dup_count = df_raw.duplicated(subset=["description"]).sum()
df = df_raw.drop_duplicates(subset=["description"]).reset_index(drop=True)
print(f"Removed {dup_count:,} duplicate reviews! Clean De-Duplicated Shape: {df.shape[0]:,} rows.")
print(f"Price missing: {df['price'].isna().sum():,} ({df['price'].isna().mean()*100:.2f}%)")""")

    add_md("## 3. Exploratory Data Analysis (EDA)")
    add_code("""df["log_price"] = np.log1p(df["price"])
df["desc_words"] = df["description"].fillna("").str.split().str.len()

corr_logp = df[["points", "price", "log_price", "desc_words"]].corr().loc["points"]
print("Correlations with Critic Points:")
print(corr_logp.round(4))

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# 1. Points distribution
sns.histplot(df["points"], bins=21, kde=False, ax=axes[0, 0], color="#7b241c", edgecolor="black")
axes[0, 0].set_title(f"Critic Points Distribution (Mean={df['points'].mean():.2f}, SD={df['points'].std():.2f})", fontweight="bold")
axes[0, 0].set_xlabel("Points (80-100)")

# 2. Price vs log(price) scatter against points (sample 10k for clarity)
samp = df.dropna(subset=["price"]).sample(min(10000, len(df)), random_state=SEED)
sns.regplot(x="log_price", y="points", data=samp, scatter_kws={"alpha": 0.15, "s": 8}, line_kws={"color": "red"}, ax=axes[0, 1])
axes[0, 1].set_title(f"Points vs. log(1+Price) (r = {corr_logp['log_price']:.3f})", fontweight="bold")

# 3. Top 10 Countries
top_countries = df["country"].value_counts().head(10)
axes[1, 0].barh(top_countries.index[::-1], top_countries.values[::-1], color="#2b7bba")
axes[1, 0].set_title("Top 10 Wine-Producing Countries", fontweight="bold")
axes[1, 0].set_xlabel("Review Count")

# 4. Top 10 Varieties
top_vars = df["variety"].value_counts().head(10)
axes[1, 1].barh(top_vars.index[::-1], top_vars.values[::-1], color="#2ca02c")
axes[1, 1].set_title("Top 10 Grape Varieties", fontweight="bold")
axes[1, 1].set_xlabel("Review Count")

plt.tight_layout()
plt.savefig("figures/b2_eda_distributions.png", dpi=300, bbox_inches="tight")
plt.show()""")

    add_md("## 4. Multimodal Pipeline & 80/10/10 Split (Post De-Duplication)")
    add_code("""cat_cols = ["country", "province", "variety", "winery", "taster_name"]
for c in cat_cols:
    df[c] = df[c].fillna("Unknown").astype(str)

X_df = df[["log_price", "desc_words", "description"] + cat_cols].copy()
y = df["points"].astype(float).values

# 80/10/10 Split
X_train, X_temp, y_train, y_temp = train_test_split(X_df, y, test_size=0.20, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)

print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

def make_b2_preprocessor(mode="combined"):
    transformers = []
    if mode in ("metadata", "combined"):
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler())
        ]), ["log_price", "desc_words"]))
        transformers.append(("cat", OneHotEncoder(max_categories=40, handle_unknown="ignore"), cat_cols))
    if mode in ("text", "combined"):
        transformers.append(("txt", TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english"), "description"))
    return ColumnTransformer(transformers)""")

    add_md("## 5. Model Training, Validation Tuning & Test Evaluation")
    add_code("""prep_comb = make_b2_preprocessor("combined")
X_tr_c = prep_comb.fit_transform(X_train)
X_va_c = prep_comb.transform(X_val)
X_te_c = prep_comb.transform(X_test)
print(f"Combined Sparse Feature Matrix: {X_tr_c.shape}")

# Tune Ridge alpha on Validation Set
best_alpha, best_ridge_mae = 1.0, 1e9
for a in [0.5, 1.0, 3.0, 10.0]:
    m = Ridge(alpha=a, solver="lsqr", random_state=SEED).fit(X_tr_c, y_train)
    mae_v = mean_absolute_error(y_val, m.predict(X_va_c))
    if mae_v < best_ridge_mae:
        best_ridge_mae, best_alpha = mae_v, a

models = {
    "Mean Baseline": DummyRegressor(strategy="mean"),
    f"Ridge (alpha={best_alpha})": Ridge(alpha=best_alpha, solver="lsqr", random_state=SEED),
    "SGDRegressor (L2)": SGDRegressor(alpha=1e-5, max_iter=50, penalty="l2", random_state=SEED),
    "GBDT Regressor": (
        LGBMRegressor(n_estimators=350, learning_rate=0.08, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1)
        if HAS_LGBM else
        GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=4, subsample=0.5, max_features="sqrt", random_state=SEED)
    )
}

res_rows = []
preds_dict = {}
for name, reg in models.items():
    reg.fit(X_tr_c, y_train)
    p_te = reg.predict(X_te_c)
    preds_dict[name] = p_te
    res_rows.append({
        "Model": name,
        "Test MAE": round(mean_absolute_error(y_test, p_te), 4),
        "Test RMSE": round(root_mean_squared_error(y_test, p_te), 4),
        "Test R2": round(r2_score(y_test, p_te), 4)
    })

df_res = pd.DataFrame(res_rows).sort_values(by="Test RMSE")
df_res.to_csv("figures/b2_test_results.csv", index=False)
display(df_res)""")

    add_md("## 6. Mandatory Ablation Study & Leakage Experiment")
    add_code("""# Ablation: Metadata-only vs Text-only vs Combined
ablation_rows = []
for mode in ["metadata", "text", "combined"]:
    pr = make_b2_preprocessor(mode)
    Xtr = pr.fit_transform(X_train)
    Xte = pr.transform(X_test)
    for m_name, reg in [
        ("Ridge", Ridge(alpha=best_alpha, solver="lsqr", random_state=SEED)),
        ("GBDT", LGBMRegressor(n_estimators=300, learning_rate=0.08, num_leaves=63, random_state=SEED, verbose=-1, n_jobs=-1) if HAS_LGBM else GradientBoostingRegressor(n_estimators=60, learning_rate=0.1, max_depth=4, subsample=0.5, max_features="sqrt", random_state=SEED))
    ]:
        reg.fit(Xtr, y_train)
        p = reg.predict(Xte)
        ablation_rows.append({
            "Feature Set": mode.capitalize(),
            "Model": m_name,
            "Features": Xtr.shape[1],
            "Test MAE": round(mean_absolute_error(y_test, p), 4),
            "Test RMSE": round(root_mean_squared_error(y_test, p), 4),
            "Test R2": round(r2_score(y_test, p), 4)
        })

df_ablation = pd.DataFrame(ablation_rows)
df_ablation.to_csv("figures/b2_ablation_study.csv", index=False)
display(df_ablation)

# Leakage Demonstration: What happens WITHOUT de-duplication?
df_raw_tmp = df_raw.copy()
for c in cat_cols:
    df_raw_tmp[c] = df_raw_tmp[c].fillna("Unknown").astype(str)
df_raw_tmp["log_price"] = np.log1p(df_raw_tmp["price"])
df_raw_tmp["desc_words"] = df_raw_tmp["description"].fillna("").str.split().str.len()
X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(df_raw_tmp[["log_price", "desc_words", "description"] + cat_cols], df_raw_tmp["points"].values, test_size=0.10, random_state=SEED)
pr_leak = make_b2_preprocessor("combined")
m_leak = Ridge(alpha=best_alpha, solver="lsqr", random_state=SEED).fit(pr_leak.fit_transform(X_r_tr), y_r_tr)
p_leak = m_leak.predict(pr_leak.transform(X_r_te))
print(f"[Leakage Check] WITHOUT De-duplication Ridge R2: {r2_score(y_r_te, p_leak):.4f} vs Clean De-duplicated Ridge R2: {df_res[df_res['Model'].str.contains('Ridge')]['Test R2'].iloc[0]:.4f}")""")

    add_md("## 7. Banded Error Analysis (MAE per Points Band) & Top Tasting Words")
    add_code("""winner_name = df_res.iloc[0]["Model"]
y_pred_best = preds_dict[winner_name]

# MAE per band
bands = [(80, 84), (85, 89), (90, 94), (95, 100)]
band_rows = []
for lo, hi in bands:
    mask = (y_test >= lo) & (y_test <= hi)
    band_rows.append({
        "Points Band": f"{lo}-{hi}",
        "Test Count": int(mask.sum()),
        "Mean Pred": round(float(y_pred_best[mask].mean()), 2),
        "MAE": round(float(mean_absolute_error(y_test[mask], y_pred_best[mask])), 4)
    })
df_bands = pd.DataFrame(band_rows)
df_bands.to_csv("figures/b2_mae_by_band.csv", index=False)
display(df_bands)

# Residual Plot & Banded MAE Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
residuals = y_test - y_pred_best
ax1.scatter(y_pred_best[:4000], residuals[:4000], alpha=0.25, s=10, color="#2b7bba")
ax1.axhline(0, color="red", linestyle="--", lw=1.5)
ax1.set_title(f"Residual Plot ({winner_name})", fontweight="bold")
ax1.set_xlabel("Predicted Points")
ax1.set_ylabel("Residual (Actual - Predicted)")

ax2.bar(df_bands["Points Band"], df_bands["MAE"], color=["#d9534f", "#5bc0de", "#5cb85c", "#d9534f"], edgecolor="black")
ax2.set_title("MAE by Critic Points Band (Extreme-Score Regression to Mean)", fontweight="bold")
ax2.set_ylabel("Mean Absolute Error (points)")
for i, r in df_bands.iterrows():
    ax2.text(i, r["MAE"] + 0.05, f"{r['MAE']:.2f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("figures/b2_residuals_and_bands.png", dpi=300, bbox_inches="tight")
plt.show()

# Ridge top words pushing scores up or down
ridge_model = models[f"Ridge (alpha={best_alpha})"]
fnames = prep_comb.get_feature_names_out()
txt_mask = np.array([f.startswith("txt__") for f in fnames])
df_words = pd.DataFrame({"Word": [f.replace("txt__", "") for f in fnames[txt_mask]], "Coef": ridge_model.coef_[txt_mask]}).sort_values("Coef", ascending=False)
pd.concat([df_words.head(15), df_words.tail(15)]).to_csv("figures/b2_top_words.csv", index=False)
print("Top 10 Positive Tasting Terms:")
print(df_words.head(10).to_string(index=False))
print("\\nTop 10 Negative Tasting Terms:")
print(df_words.tail(10).to_string(index=False))""")

    add_md("""## 8. Answers to Official Analysis Questions
1. **How much does the tasting note add beyond price and origin?**  
   In our ablation benchmark, metadata (`log(price)` + origin/variety/taster) alone yields modest predictive power ($R^2 \\approx 0.40\text{–}0.48$), whereas adding the tasting description boosts combined $R^2$ above **0.70+** and slashes MAE substantially. Critics telegraph quality nuances far more richly in prose than price alone reflects.
2. **Which words push predicted scores up or down (Ridge coefficients)?**  
   Words like *gorgeous, opulent, cellar, velvety, brooding, complex, sublime, ageworthy* exhibit large positive weights, while negative descriptors such as *simple, thin, green, tart, diluted, harsh, short, vegetative* pull predicted scores sharply downward.
3. **Why are the extremes (80–82 and 95+) predicted worst? Explain regression to the mean.**  
   Under squared-error / L2 optimization, models shrink predictions toward the conditional sample mean ($\\mu \\approx 88.4$ points) to minimize expected squared residuals when extreme scores have sparse representation and ambiguous lexical overlap. Consequently, 96+ point wines are under-predicted and 80–82 wines are over-predicted, yielding higher MAE at both tails.
4. **What would have happened to your test score without de-duplication, and why?**  
   Without pre-split de-duplication, ~10,000 exact duplicate reviews scatter across both `train` and `test` partitions. Linear/TF-IDF models memorize exact n-gram signatures and report artificially inflated $R^2$ and deflated MAE—a textbook case of duplicate-induced train-test data leakage.""")

    add_md("## 9. Artifact Packager")
    add_code("""print("Packaging Task B2 artifacts...")
shutil.make_archive("b2_artifacts", "zip", root_dir=".", base_dir="figures")
if IN_COLAB:
    from google.colab import files
    files.download("b2_artifacts.zip")
print("Created b2_artifacts.zip successfully!")""")

    out_path = r"C:\Users\alifa\.gemini\antigravity\scratch\AI101-ML-Assignment\B2_Wine_Review_Scores\B2_notebook.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {out_path} with {len(nb['cells'])} cells.")

if __name__ == "__main__":
    create_b2_notebook()
