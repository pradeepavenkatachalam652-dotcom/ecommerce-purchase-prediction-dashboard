# E-Commerce Customer Purchase Prediction (Logistic Regression)

Binary classification pipeline predicting whether an e-commerce visitor completes a purchase (`Purchase` = `1`) using **Logistic Regression** inside a leakage-safe `scikit-learn` `Pipeline`.

## Dataset Overview
- **File:** `Ecommerce_Purchase_Prediction_DataSet.csv`
- **Dimensions:** 10,000 rows × 19 columns (`Customer_ID` excluded, `Purchase` target)
- **Target Balance:** ~64.8% buyers (`1`) / ~35.2% non-buyers (`0`)
- **Missingness:** 11 columns contained missing values before imputation; 0 duplicate rows

## Pipeline & Preprocessing
1. **IQR Outlier Capping:** Clipped extreme numeric values on the 12 numeric features (`1.5 × IQR` fences) prior to splitting.
2. **Stratified Train/Test Split:** 80% train (`8,000` rows) / 20% test (`2,000` rows), `random_state=42`.
3. **ColumnTransformer:**
   - **Numeric (12 cols):** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical (5 cols):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")`
4. **Model:** `LogisticRegression(max_iter=1000, random_state=42)`

## Test-Set Performance (~0.5 Threshold)
- **Accuracy:** ~70.25%
- **Buyer Recall (`1`):** ~86.96% (strong capture of likely purchasers)
- **ROC-AUC:** ~0.7400
- **Trade-off Note:** Higher recall on class `1` comes with lower recall on class `0` (more false positives), making probability threshold tuning a natural next step for targeted campaigns.

## Visualizations
- ![Confusion Matrix and ROC Curve](Screenshots/confusion_matrix_roc.png) — Confusion matrix and ROC curve
- ![Top Logistic Regression Coefficients](Screenshots/feature_importance.png) — Top positive and negative log-odds coefficients
  
## Artifacts
- `ecommerce_purchase_logreg.ipynb` — End-to-end Google Colab notebook with outputs
- `purchase_logreg_pipeline.joblib` — Serialized preprocessing + model pipeline
