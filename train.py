import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

# ===============================
# 1️⃣ Load Dataset
# ===============================
df = pd.read_csv("wesad-chest-combined-classification-hrv.csv")
df.columns = df.columns.str.strip()

print("Dataset Shape:", df.shape)

# ===============================
# 2️⃣ Remove Duplicates (Important)
# ===============================
df.drop_duplicates(inplace=True)

# ===============================
# 3️⃣ Feature Selection
# ===============================
features = [
    "HR","RMSSD","SDRR","LF","HF",
    "LF_HF","pNN50","SD1","SD2"
]

X = df[features]
y = df["condition label"]

# ===============================
# 4️⃣ Train-Test Split (Stratified)
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# 5️⃣ Scaling
# ===============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 6️⃣ More Regularized XGBoost
# ===============================
model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=150,
    max_depth=4,              # reduced depth
    learning_rate=0.05,       # smaller learning rate
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.3,                # regularization
    reg_alpha=0.5,            # L1
    reg_lambda=1.0,           # L2
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

# ===============================
# 7️⃣ Cross Validation (5-fold)
# ===============================
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=kfold,
    scoring="f1_macro"
)

print("\nCross Validation F1 (macro):", cv_scores)
print("Mean CV F1:", np.mean(cv_scores))

# ===============================
# 8️⃣ Train Final Model
# ===============================
model.fit(X_train, y_train)

# ===============================
# 9️⃣ Evaluation
# ===============================
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nTest F1 Macro:", f1_score(y_test, y_pred, average="macro"))

# ===============================
# 🔟 Save Model
# ===============================
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/stress_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel Saved Successfully.")