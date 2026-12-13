# Amazon Prime Movies & Shows — Age Rating Classifier

An end-to-end machine learning classification project that predicts the age-rating category of Amazon Prime Video titles (`ALL`, `Older Kids`, `Teens`, `Young Adults`, and `Adults`) using catalog metadata.

## Project Structure

```text
Amazon-Prime-Age-Rating-Classifier/
|-- Amazon Prime Movies and Shows/

|   |-- data/
|   |   |-- raw/                 # Original amazon_prime_titles.csv (read-only)
|   |   `-- processed/           # Cleaned dataset (Amazon_prime_cleaned.csv)
|   |-- models/
|   |   `-- model.pkl            # Saved RandomForest model + fitted preprocessors
|   |-- notebooks/
|   |   `-- eda_feature_engg.ipynb  # Exploratory Data Analysis & feature engineering
|   |-- src/
|   |   |-- train.ipynb          # Leak-free preprocessing, tuning, evaluation & pickle export
|   |   `-- predict.ipynb        # Inference notebook for unseen titles
|   `-- requirements.txt
`-- README.md
```

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r "Amazon Prime Movies and Shows/requirements.txt"
   ```

2. **Train, evaluate, and serialize the model:**
   Open and run `src/train.ipynb` from top to bottom to fit the preprocessors, tune `RandomForestClassifier`, evaluate test metrics, and export `models/model.pkl`.

3. **Run inference on new titles:**
   Open and run `src/predict.ipynb` to load `models/model.pkl` and generate age-rating predictions for unseen titles.

## Methodology

* **Target Engineering:** Mapped raw maturity ratings into 5 clean age buckets (`ALL`, `Older Kids`, `Teens`, `Young Adults`, `Adults`) and filtered out `Unknown` and `Unrated` entries.
* **Feature Engineering:** Extracted `movie_mins` and `tv_seasons` from `duration` alongside `type` and `release_year`.
* **Leak-Free Preprocessing:** Performed an 80/20 stratified `train_test_split` *before* fitting `SimpleImputer` (median), `StandardScaler`, and `OneHotEncoder` strictly on the training set.
* **Model Selection & Tuning:** Evaluated candidate classifiers with 5-fold cross-validation (`f1_macro`), selected `RandomForestClassifier`, tuned hyperparameters via `RandomizedSearchCV`, and serialized the model and fitted preprocessors together using `pickle`.

## Results

### 5-Fold Cross-Validation Comparison

| Model | CV Macro F1 (Mean) | Spread (Std) |
| :--- | :---: | :---: |
| Logistic Regression | 0.320 | 0.011 |
| Decision Tree | 0.335 | 0.008 |
| **Random Forest** | **0.347** | **0.009** |

### Final Test Set Performance (Tuned Random Forest)
* **Accuracy:** `0.404`
* **Macro F1:** `0.400`

```text
              precision    recall  f1-score   support

         ALL       0.55      0.60      0.58       304
      Adults       0.43      0.47      0.45       467
  Older Kids       0.26      0.40      0.31       169
       Teens       0.48      0.23      0.31       544
Young Adults       0.30      0.43      0.36       310

    accuracy                           0.40      1794
   macro avg       0.41      0.42      0.40      1794
weighted avg       0.43      0.40      0.40      1794
```

## Conclusion

This project predicts Amazon Prime age ratings across five buckets (`ALL`, `Older Kids`, `Teens`, `Young Adults`, and `Adults`) after filtering out `Unknown` and `Unrated` titles. Following a leak-free workflow (`train_test_split` prior to fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`), 5-fold cross-validation identified **`RandomForestClassifier`** (`0.347` CV Macro F1) as stronger than `LogisticRegression` (`0.320`) and `DecisionTreeClassifier` (`0.335`). Tuning the model with `RandomizedSearchCV` lifted final test performance to **`0.400` Macro F1** (**`0.404` accuracy** across 1,794 test titles). The `ALL` category separated most cleanly (`0.58` F1) with minimal extreme confusion against `Adults`, whereas most errors occurred along adjacent age boundaries—particularly between `Adults` and `Young Adults`—and `Teens` recall dropped to `0.23` due to `class_weight="balanced"` shifting predictions toward smaller buckets like `Older Kids`. Overall, building a reproducible end-to-end training and inference workflow showed that informative features matter far more than model tuning alone, leaving genre indicators, text extraction from `description`, and `class_weight` calibration as clear next steps for a future version.
