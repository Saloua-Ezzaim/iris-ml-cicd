import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

def evaluate():
    df = pd.read_csv("data/iris.csv")

    # Encode species
    le = LabelEncoder()
    df["species"] = le.fit_transform(df["species"])

    # Prepare data
    X = df.drop("species", axis=1)
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = joblib.load("models/model.pkl")
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print("Accuracy:", acc)

if __name__ == "__main__":
    evaluate()
