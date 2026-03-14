import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from preprocess import load_data, feature_engineering, preprocess


# Load data
train, test = load_data(
    "data/application_train.csv",
    "data/application_test.csv"
)

train = feature_engineering(train)
test = feature_engineering(test)

y = train["TARGET"]
X = train.drop(["TARGET", "SK_ID_CURR"], axis=1)

X = preprocess(X)

# Load model
model = joblib.load("results/model/my_own_model.pkl")

# SHAP explainer
explainer = shap.TreeExplainer(model)

# Compute shap values
shap_values = explainer.shap_values(X)

# Predict probabilities
pred = model.predict_proba(X)[:,1]

train["PRED"] = pred


# -----------------------------
# Select Clients
# -----------------------------

# Correct prediction example
correct_client = train[
    (train["TARGET"] == 1) & (train["PRED"] > 0.5)
].iloc[0]

# Wrong prediction example
wrong_client = train[
    (train["TARGET"] == 1) & (train["PRED"] < 0.5)
].iloc[0]

# Test client
test_client = test.iloc[0]


# -----------------------------
# Function to generate report
# -----------------------------

def generate_client_report(client_index, name):

    shap.force_plot(
        explainer.expected_value,
        shap_values[client_index],
        X.iloc[client_index],
        matplotlib=True
    )

    plt.title(f"Client Explanation: {name}")

    plt.savefig(
        f"results/clients_outputs/{name}.pdf",
        bbox_inches="tight"
    )

    plt.close()


# Generate reports
generate_client_report(correct_client.name, "client1_correct_train")

generate_client_report(wrong_client.name, "client2_wrong_train")

generate_client_report(0, "client_test")

print("Client reports generated.")