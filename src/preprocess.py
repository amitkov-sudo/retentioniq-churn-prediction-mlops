import pandas as pd
import numpy as np

def preprocess_features(df: pd.DataFrame):
    df["Churn"] = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
    y = df["Churn"].values
    X = df.drop("Churn", axis=1)
    X = pd.get_dummies(X, drop_first=True)
    return X, y