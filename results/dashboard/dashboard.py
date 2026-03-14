import dash
from dash import dcc, html
from dash.dependencies import Input, Output

import pandas as pd
import joblib
import shap

from scripts.preprocess import load_data, feature_engineering, preprocess


# Load data
train, test = load_data(
    "../../data/application_train.csv",
    "../../data/application_test.csv"
)

train = feature_engineering(train)

y = train["TARGET"]
X = train.drop(["TARGET","SK_ID_CURR"], axis=1)

X = preprocess(X)

model = joblib.load("../model/my_own_model.pkl")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Dash app
app = dash.Dash(__name__)

app.layout = html.Div([

    html.H1("Credit Scoring Dashboard"),

    dcc.Input(
        id="client_id",
        type="number",
        placeholder="Enter client index"
    ),

    html.Div(id="score_output")
])


@app.callback(
    Output("score_output","children"),
    Input("client_id","value")
)
def update_output(client_id):

    if client_id is None:
        return "Enter a client id"

    prob = model.predict_proba([X.iloc[client_id]])[0][1]

    return f"Probability of Default: {prob:.2f}"


if __name__ == "__main__":
    app.run(debug=True)