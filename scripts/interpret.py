# this file implementation is added to the train.py file
import shap
import joblib
import pandas as pd

model = joblib.load("results/model/my_own_model.pkl")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)

shap.summary_plot(shap_values, X)
