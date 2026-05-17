# src/train.py

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
from sklearn.model_selection import GridSearchCV
from data_preprocessing  import preprocess

X_train, X_test, y_train, y_test, feature_names = preprocess()

# ---- Define models ----
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    "XGBoost":             XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6,
                                         scale_pos_weight=3, use_label_encoder=False,
                                         eval_metric='logloss', random_state=42),
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1":        f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
    }
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "Failure"]))

# ---- Results comparison table ----
results_df = pd.DataFrame(results).T.round(4)
print("\n=== Model Comparison ===")
print(results_df.to_string())

# ---- Hyperparameter tuning for best model (XGBoost) ----
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6],
    'learning_rate': [0.05, 0.1],
}
grid = GridSearchCV(
    XGBClassifier(scale_pos_weight=3, use_label_encoder=False,
                  eval_metric='logloss', random_state=42),
    param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
)
grid.fit(X_train, y_train)
print(f"\nBest XGBoost params: {grid.best_params_}")

best_model = grid.best_estimator_

# ---- Confusion matrix ----
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Failure"])
disp.plot(cmap="Blues")
plt.title("XGBoost Confusion Matrix")
plt.savefig("reports/confusion_matrix.png", dpi=150)

# ---- Feature importance ----
importances = best_model.feature_importances_
feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df.sort_values('Importance', ascending=True, inplace=True)

plt.figure(figsize=(8, 5))
plt.barh(feat_df['Feature'], feat_df['Importance'], color='steelblue')
plt.title("Feature Importance — XGBoost")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("reports/feature_importance.png", dpi=150)
plt.show()

# ---- Save best model ----
joblib.dump(best_model, "models/best_model.pkl")
print("\nBest model saved to models/best_model.pkl")