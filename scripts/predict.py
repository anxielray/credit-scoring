import pandas as pd
import joblib

from preprocess import load_data, feature_engineering, preprocess


# Load datasets
train, test = load_data(
    "data/application_train.csv",
    "data/application_test.csv"
)

# Feature engineering
train = feature_engineering(train)
test = feature_engineering(test)

# Prepare train features (to get reference columns)
y = train["TARGET"]
X_train = train.drop(["TARGET", "SK_ID_CURR"], axis=1)

# Prepare test features
ids = test["SK_ID_CURR"]
X_test = test.drop(["SK_ID_CURR"], axis=1)

# Preprocess both
X_train = preprocess(X_train)
X_test = preprocess(X_test)

# ------------------------------
# ALIGN TRAIN AND TEST FEATURES
# ------------------------------

X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

# Load trained model
model = joblib.load("results/model/my_own_model.pkl")

# Predictions
pred = model.predict_proba(X_test)[:,1]

# Submission
submission = pd.DataFrame({
    "SK_ID_CURR": ids,
    "TARGET": pred
})

submission.to_csv("submission.csv", index=False)

print("Submission file created: submission.csv")