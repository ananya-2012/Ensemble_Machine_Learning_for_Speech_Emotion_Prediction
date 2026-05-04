import pandas as pd
import numpy as np
import time
import os
import re
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectFromModel
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings

warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('all_handcrafted_data_comb.csv')

# Drop non-feature columns
if 'source' in df.columns:
    df.drop(columns=['source'], inplace=True)
if 'path' in df.columns:
    df.drop(columns=['path'], inplace=True)

# Clean column names (LightGBM throws errors if columns contain special JSON characters)
df.columns = [re.sub(r'[^\w\s]', '', str(col)) for col in df.columns]

# Handle any missing values safely
df.fillna(0, inplace=True)

X = df.drop(columns=['class'])
y = df['class']

le = LabelEncoder()
y = le.fit_transform(y)

# 1. Train/Test Split (stratified to maintain class balances)
# Important: Split BEFORE scaling/PCA to prevent data leakage!
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print(f"Data shape: {X_train.shape} training, {X_test.shape} testing")


paper_baseline_acc = 0.958
print(f"\n--- Baseline Target ---")
print(f"Paper's Baseline (Extra Trees on raw features): {paper_baseline_acc*100:.1f}%")


print("\n--- Building Improved Pipeline ---")

# Step A: Model-Based Feature Selection (Replacing slow SHAP loop)
print("1. Selecting features using ExtraTrees feature importance...")
selector_model = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
selector_model.fit(X_train, y_train)

# Select features that have importance > median (Filters out noise fast)
selector = SelectFromModel(selector_model, prefit=True, threshold='median')
X_train_sel = selector.transform(X_train)
X_test_sel = selector.transform(X_test)
print(f"Features reduced from {X_train.shape[1]} to {X_train_sel.shape[1]}")

# Step B: Scaling
print("2. Applying StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sel)
X_test_scaled = scaler.transform(X_test_sel)

# Step C: Removed PCA
# Tree-based models (ExtraTrees, RandomForest) rely on axis-aligned splits.
# PCA rotates the feature space, which actually HARMS tree-model accuracy.
# We will feed the scaled, selected features directly into the models.
X_train_final = X_train_scaled
X_test_final = X_test_scaled

# Step D: Train Strong Models & Hyperparameter Tuning
print("\n--- Training and Tuning Models ---")

# Extra Trees tuning
print("Tuning ExtraTreesClassifier...")
et = ExtraTreesClassifier(random_state=42, n_jobs=-1)
et_params = {
    'n_estimators': [100, 300],
    'max_depth': [None, 20],
    'min_samples_split': [2, 5]
}
et_search = RandomizedSearchCV(et, et_params, n_iter=4, cv=5, scoring='accuracy', n_jobs=-1, random_state=42)
et_search.fit(X_train_final, y_train)
best_et = et_search.best_estimator_
print(f"Best ExtraTrees params: {et_search.best_params_}")

# RandomForest tuning
print("Tuning RandomForestClassifier...")
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_params = {
    'n_estimators': [100, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}
rf_search = RandomizedSearchCV(rf, rf_params, n_iter=4, cv=5, scoring='accuracy', n_jobs=-1, random_state=42)
rf_search.fit(X_train_final, y_train)
best_rf = rf_search.best_estimator_
print(f"Best RandomForest params: {rf_search.best_params_}")

# Step E: Ensemble (Soft Voting)
print("\n--- Building Soft Voting Ensemble ---")
ensemble = VotingClassifier(
    estimators=[('et', best_et), ('rf', best_rf)],
    voting='soft',
    n_jobs=-1
)
# Train ensemble on the final data
ensemble.fit(X_train_final, y_train)

print("\n--- Final Model Evaluation ---")
y_pred_ens = ensemble.predict(X_test_final)

acc = accuracy_score(y_test, y_pred_ens)
prec = precision_score(y_test, y_pred_ens, average='weighted')
rec = recall_score(y_test, y_pred_ens, average='weighted')
f1 = f1_score(y_test, y_pred_ens, average='weighted')

print(f"Ensemble Accuracy : {acc:.4f} (Paper's Baseline was {paper_baseline_acc:.4f})")
print(f"Ensemble Precision: {prec:.4f}")
print(f"Ensemble Recall   : {rec:.4f}")
print(f"Ensemble F1-Score : {f1:.4f}")

if acc > paper_baseline_acc:
    print(f"\n SUCCESS: Improved accuracy by {(acc - paper_baseline_acc)*100:.2f}% over the paper's baseline of {paper_baseline_acc*100}%!")
else:
    print(f"\n Did not beat the paper's baseline of {paper_baseline_acc*100}%.")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred_ens, target_names=le.classes_))
