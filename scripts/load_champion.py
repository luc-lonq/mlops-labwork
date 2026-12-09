import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.pyfunc.load_model("models:/credit-default@champion")

rows = pd.read_csv("data/sample/credit_sample.csv").drop(columns=["default"]).head(5)
print("Predictions:", model.predict(rows))