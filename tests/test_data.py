import pandas as pd

def test_data_exists():
    df = pd.read_csv("data/iris.csv")
    assert not df.empty
