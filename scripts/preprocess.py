import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def load_data(train_path, test_path):

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    return train, test


def feature_engineering(df):

    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]

    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]

    df["EMPLOYED_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]

    return df


def preprocess(df):

    numeric_cols = df.select_dtypes(include=["int64","float64"]).columns

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df