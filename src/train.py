import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

def train_model():
    df = pd.read_csv("data/iris.csv")

    # Encoder la colonne species → 0,1,2
    le = LabelEncoder()
    df["species"] = le.fit_transform(df["species"])

    X = df.drop("species", axis=1)
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(le, "models/label_encoder.pkl")

    print("Model trained and saved!")
    print("Classes:", le.classes_)

if __name__ == "__main__":
    train_model()
