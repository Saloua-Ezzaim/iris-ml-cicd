import pandas as pd

def test_columns():
    df = pd.read_csv("data/iris.csv")
    expected_cols = {"sepal_length", "sepal_width", "petal_length", "petal_width", "species"}
    assert set(df.columns) == expected_cols
