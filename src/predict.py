import joblib

def predict(sample):
    model = joblib.load("models/model.pkl")
    le = joblib.load("models/label_encoder.pkl")

    pred = model.predict([sample])
    class_name = le.inverse_transform(pred)[0]

    return class_name

if __name__ == "__main__":
    print(predict([5.1, 3.5, 1.4, 0.2]))
