import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

from preprocess import load_data, feature_engineering, preprocess


train, test = load_data(
    "data/application_train.csv",
    "data/application_test.csv"
)

# Feature engineering
train = feature_engineering(train)

y = train["TARGET"]
X = train.drop(["TARGET", "SK_ID_CURR"], axis=1)

# Preprocess
X = preprocess(X)

# Train validation split
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predictions
pred = model.predict_proba(X_valid)[:,1]

auc = roc_auc_score(y_valid, pred)

print("Validation AUC:", auc)

# Save model
joblib.dump(model, "results/model/my_own_model.pkl")

import matplotlib.pyplot as plt

importance = model.feature_importances_

features = X.columns

plt.barh(features, importance)
plt.title("Feature Importance")
plt.show()

import matplotlib.pyplot as plt

# Feature importance
importances = model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(importance_df.head(20))

# Plot
plt.figure(figsize=(10,6))
plt.barh(
    importance_df.head(20)["feature"],
    importance_df.head(20)["importance"]
)

plt.title("Top 20 Feature Importances")
plt.gca().invert_yaxis()

plt.savefig("results/model/feature_importance.png")
plt.close()