# Dataset & Execution Guide: Task A1 (Breast Cancer Diagnosis)

## 1. Dataset Overview
- **Dataset Source:** UCI Machine Learning Repository (ID 17): [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **Direct API Access:** `sklearn.datasets.load_breast_cancer()` or `ucimlrepo.fetch_ucirepo(id=17)`
- **Official Citation:** W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," *IS&T/SPIE International Symposium on Electronic Imaging: Science and Technology*, vol. 1905, pp. 861–870, 1993.
- **Dataset Scope:** 569 samples $\times$ 30 real-valued cell-nucleus features (10 measurements $\times$ mean, standard error, worst).
- **Target Variable:** Binary Diagnosis — **Malignant (`1`, $N=212$)** vs. **Benign (`0`, $N=357$)**. *(Note: In scikit-learn's default loader, `0` encodes malignant; this notebook explicitly remaps `1 = Malignant` so recall, precision, and F1 reflect clinical malignancy screening.)*

## 2. Reproducibility & Leakage Prevention
- Stratified 80/20 train/test split (`455` train / `114` test) with `random_state=42`.
- `StandardScaler` is encapsulated inside `scikit-learn` `Pipeline` objects fitted strictly on the training folds.
- High-recall threshold tuning (Malignant Recall $\ge 0.95$) is analyzed systematically on predicted probabilities.

## 3. Execution
Run `A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb` sequentially top-to-bottom. All figures are automatically written to `figures/`.
