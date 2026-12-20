# AI-Driven Fraud Detection with Imbalanced Learning

**Domain:** Cybersecurity & Risk Analytics | Machine Learning  
**Technologies:** Python, Pandas, Scikit-Learn, Matplotlib  
**Focus:** Imbalanced Classification, Threshold Tuning, Model Interpretability

## 1. Abstract
Fraud detection is a highly imbalanced binary classification problem where standard accuracy is misleading. A naive model predicting all transactions as legitimate can still achieve 95% accuracy while detecting zero fraud cases.

This project implements a robust Random Forest pipeline that explicitly addresses class imbalance through balanced class-weighting, stratified evaluation, and threshold tuning. The model is evaluated primarily on **Precision-Recall AUC (PR-AUC)** and **ROC-AUC**, rather than accuracy alone.

## 2. Problem Statement
- Dataset is highly imbalanced: **95% Legitimate vs 5% Fraud**
- False Negatives (missed fraud) are far more costly than False Positives
- Goal: Maximize Fraud Recall while maintaining acceptable Precision

## 3. Dataset
- **Source:** Synthetic transaction data generated for methodology demonstration
- **Size:** 10,000 samples, 10 numerical features
- **Target:** `is_fraud` (0 = Legitimate, 1 = Fraud)
- **Limitation:** Real banking data is unavailable due to privacy constraints. The pipeline is designed for direct transfer to real-world datasets.

> Note: Synthetic data is used to validate the methodology, not to claim real-world fraud performance.

## 4. Methodology

### 4.1 Data Splitting
- Stratified Train-Test Split (80/20) to preserve the 95:5 fraud ratio in both sets
- 5-Fold Stratified Cross-Validation for robust evaluation

### 4.2 Model
- **Algorithm:** Random Forest Classifier
- **n_estimators:** 200
- **max_depth:** 12
- **class_weight:** `balanced_subsample` (to handle imbalance)
- **n_jobs:** -1

### 4.3 Evaluation Strategy
Accuracy is reported for reference only. Primary metrics are:
- **PR-AUC (Average Precision):** Most important for imbalanced data
- **ROC-AUC**
- **Precision, Recall, F1-Score** for Fraud class
- **Confusion Matrix**
- **Threshold Tuning (0.3, 0.4, 0.5)** to improve Fraud Recall

## 5. Results

![Feature Importance](fraud_comparison.png)
| Model | PR-AUC | Recall @ 0.3 Threshold |
| :--- | :--- | :--- |
| Logistic Regression | 0.361 | 0.273 |
| Random Forest | 0.603 | 0.482 |
| XGBoost | 0.613 | 0.436 |

XGBoost achieved the highest PR-AUC (0.613), while Random Forest achieved the highest Recall (0.482).
### 5.1 Classification Performance
The model achieves strong separation between classes, with PR-AUC used as the primary evaluation metric.

### 5.2 Key Finding: Threshold Tuning
Default threshold (0.5) is not optimal for fraud detection. Lowering the threshold to **0.3** significantly improves Fraud Recall, which is critical in a real enterprise setting where missing a fraud case is more costly than a false alarm.

### 5.3 Feature Importance
Feature importance analysis identifies `Feature_0` as the most influential predictor, providing model interpretability for risk analysts.

**Visualizations Included:**
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance Plot

---

## 6. How to Run

```bash
pip install -r requirements.txt
