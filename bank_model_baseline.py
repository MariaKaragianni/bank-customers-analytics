# Προβλεπτικό μοντέλο: Logistic Regression Baseline

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, RocCurveDisplay

# Φόρτωση δεδομένων
df = pd.read_csv("bank.csv", sep=",")
print("Δεδομένα:", df.shape)

# Προετοιμασία target & features
y = (df['deposit'] == 'yes').astype(int)
x = df.drop(columns=['deposit'])

cat_cols = x.select_dtypes(include='object').columns.tolist()
num_cols = x.select_dtypes(exclude='object').columns.tolist()

print("Κατηγορικές:", cat_cols)
print("Αριθμητικές:", num_cols)

# ColumnTransformer για κατηγορικά 
preprocess = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('num', 'passthrough', num_cols)
    ]
)

# Pipeline με Logistic Regression 
model = Pipeline([
    ('prep', preprocess),
    ('clf', LogisticRegression(max_iter=500, random_state=42))
])

# Train/Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# Εκπαίδευση
model.fit(X_train, y_train)

# Προβλέψεις
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Αξιολόγηση 
print("\n----- Classification Report -----")
print(classification_report(y_test, y_pred, digits=3))

roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC AUC Score: {roc_auc:.3f}")

# ROC Curve 
RocCurveDisplay.from_predictions(y_test, y_prob)
plt.title("ROC Curve — Logistic Regression Baseline")
plt.show()

# Feature Importance

# Ανάκτηση του μοντέλου από το pipeline
clf = model.named_steps['clf']
encoder = model.named_steps['prep'].named_transformers_['cat']

# Ονόματα μεταβλητών μετά το encoding
encoded_features = encoder.get_feature_names_out(cat_cols)
feature_names = np.concatenate([encoded_features, num_cols])

# Συντελεστές (coefficients) του logistic regression
coefs = clf.coef_[0]

# Δημιουργία DataFrame με συντελεστές και ταξινόμηση
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefs,
    'Abs_Coefficient': np.abs(coefs)
}).sort_values(by='Abs_Coefficient', ascending=False)

# Εμφάνιση top 15
print("\n----- Top 15 πιο σημαντικά χαρακτηριστικά -----")
print(importance_df.head(15))

# Οπτικοποίηση
top_n = 15
plt.figure(figsize=(10, 6))
sns.barplot(
    data=importance_df.head(top_n),
    x='Coefficient', y='Feature',
    palette='coolwarm'
)
plt.title(f"Top {top_n} σημαντικά χαρακτηριστικά (Logistic Regression)", fontsize=14, fontweight='bold')
plt.axvline(0, color='black', linestyle='--')
plt.tight_layout()
plt.show()

# Export: αποθήκευση μοντέλου & προβλέψεων (Power BI–ready) ---
import os, joblib

os.makedirs("artifacts", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Αποθήκευση ολόκληρου του pipeline (preprocessing + μοντέλο)
model_path = os.path.join("artifacts", "bank_model_baseline.pkl")
joblib.dump(model, model_path)
print(f"[OK] Saved model → {model_path}")

# Αποθήκευση προβλέψεων για το test set
preds = pd.DataFrame({
    "prob_yes": y_prob,
    "pred_label": y_pred,
    "actual": y_test.values
})
scores_path = os.path.join("outputs", "predictions_baseline.csv")
preds.to_csv(scores_path, index=False)
print(f"[OK] Saved predictions → {scores_path}")

# export και των feature importances που έβγαλες
try:
    importance_path = os.path.join("outputs", "feature_importance_logreg.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"[OK] Saved feature importance → {importance_path}")
except NameError:
    print("[i] Feature importance dataframe (importance_df) δεν βρέθηκε στο scope. Παράλειψη export.")
