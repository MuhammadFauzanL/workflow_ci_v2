from pathlib import Path
import sys
import types

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path("student_performance_preprocessing/student_performance_clean.csv")
TARGET_COLUMN = "FinalGrade"


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    if "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = torch_stub

    mlflow.sklearn.autolog()

    with mlflow.start_run():
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        print(f"MAE: {mean_absolute_error(y_test, predictions):.4f}")
        print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.4f}")
        print(f"R2: {r2_score(y_test, predictions):.4f}")


if __name__ == "__main__":
    main()
