**Name:** Ritik Agrawal  
**Roll Number:** DA25M026
---
# DA5401 Assignment 4: GMM-Based Synthetic Sampling for Imbalanced Data

## 📌 Overview
This assignment extends the work on **class imbalance in fraud detection** (Assignment 3).  
We apply **Gaussian Mixture Models (GMMs)** to generate synthetic samples for the minority (fraud) class, and also explore a **Clustering-Based Undersampling (CBU) + GMM hybrid approach**.  
The goal is to compare performance with the baseline logistic regression classifier and evaluate trade-offs between **precision, recall, and F1-score**.

---

## 🚀 Tasks Implemented

### Part A: Baseline Model
- Loaded the **Credit Card Fraud Detection dataset** (`creditcard.csv`).
- Explored class imbalance visually.
- Trained **Logistic Regression** on the raw imbalanced dataset.
- Reported baseline metrics:
  - High **precision (~0.83)** but low **recall (~0.64)** → missed many fraud cases.

### Part B: GMM-Based Resampling
1. **Optimal Components Selection**
   - Used **BIC (Bayesian Information Criterion)** to select the best number of Gaussian components.
   - Ensured minority clusters were represented without overfitting.

2. **GMM Oversampling**
   - Fitted GMM on minority class.
   - Generated synthetic minority samples until classes were balanced.
   - Observed a **large boost in recall (>0.9)** but with a sharp **drop in precision (<0.1)**.

3. **CBU + GMM Hybrid**
   - Reduced the majority class via **ClusterCentroids** to a chosen target size (`M_target = α × n_min`).
   - Applied GMM oversampling to expand minority to match this reduced majority.
   - Balanced dataset was then used to train Logistic Regression.

---

## 📊 Results Summary

| Model      | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| Baseline   | ~0.83     | ~0.64  | ~0.72    |
| GMM-1      | ~0.08     | ~0.91  | ~0.15    |
| GMM-2      | ~0.05     | ~0.89  | ~0.09    |

**Interpretation:**
- **Baseline**: Conservative, favors precision → misses many frauds.
- **GMM Oversampling**: Aggressive, favors recall → detects nearly all frauds but with many false positives.
- **GMM + CBU**: Middle ground (performance depends on chosen `α`). Helps control dataset size and precision–recall balance.

---

## ✅ Final Recommendations
- **GMM-based oversampling** captures **multi-modal fraud patterns** better than SMOTE, ensuring realistic synthetic examples.  
- It significantly increases **recall**, which is critical in fraud detection.  
- However, the **sharp drop in precision** means many false positives.  
- **Recommendation:**  
  - Use **GMM oversampling in combination with CBU** to retain majority structure and control false positives.  
  - Apply **threshold tuning** or **cost-sensitive learning** to further improve the recall–precision trade-off.  
  - For business-critical applications, prioritize **recall** (catch all frauds), but balance operational cost by reducing excessive false alerts.

---

## 📂 Dataset
The dataset used in this assignment is publicly available on Kaggle:  
👉 [Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)

- `284,807` transactions (European cardholders, September 2013).  
- `492` frauds → severe class imbalance (≈0.17%).  
- Features are anonymized (PCA-transformed) to preserve confidentiality.

---

## 📦 Dependencies
- Python 3.8+
- pandas, numpy
- scikit-learn
- imbalanced-learn (imblearn)
- matplotlib, seaborn

Install required libraries:
```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
