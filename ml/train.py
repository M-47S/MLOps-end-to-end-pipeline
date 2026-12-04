import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow import log_metrics, start_run
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split

from .model import make_pipeline
from .registry import init_experiment, init_mlflow, log_pipeline_params, register_model
from .structs import MLFLOW_CONFIG

SEED: int = int(os.getenv("RANDOM_SEED", "47"))

np.random.seed(SEED)


def load_data(path: str) -> pd.DataFrame:
    if (path is None) or (len(path) == 0):
        raise ValueError("arg 'path' must be no empty!")
    else:
        path: Path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_parquet(path)

    return df


def split_data(data: pd.DataFrame) -> list:
    "Return (X_train, X_test, y_train, y_test)"
    y = data["target"]
    X = data.drop(["target"], axis=1)

    if X.shape[1] == 1:
        X = X.squeeze(axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=True, random_state=SEED
    )

    return X_train, X_test, y_train, y_test


def train(
    data: pd.DataFrame, model: BaseEstimator, experiment_id: str | None = None
) -> tuple[BaseEstimator, str]:
    """
    return training model and run_id
    """
    X_train, X_test, y_train, y_test = split_data(data)

    # param_grid = {
    #     "clf__alpha": [0.1, 1.0, 10.0],
    #     "vect__ngram_range": [(1, 2), (1, 3)],
    #     "tfidf__use_idf": [True, False],
    # }

    # search = GridSearchCV(
    #     estimator=model,
    #     param_grid=param_grid,
    #     scoring="neg_mean_squared_error",
    #     cv=4,
    #     verbose=False,
    # )

    with start_run(experiment_id=experiment_id) as run:
        run_id = run.info.run_id

        model.fit(X=X_train, y=y_train)

        # model: BaseEstimator = search.best_estimator_

        y_ = model.predict(X_test)

        metrics = {
            "mae": mean_absolute_error(y_test, y_),
            "rmse": root_mean_squared_error(y_test, y_),
            "r2": r2_score(y_test, y_),
        }

        log_pipeline_params(
            model=model, run_id=run_id, tuned_params=model.get_params(False)
        )
        log_metrics(metrics)

    return model, run_id


def main():
    parser = argparse.ArgumentParser(description="Обучения ML-модели")
    parser.add_argument("--data", required=True, help="Путь к данным для обучения")
    parser.add_argument(
        "--alias", required=False, help="Алиас, который будет присвоен модели"
    )
    parser.add_argument(
        "--message",
        required=False,
        help="Сообщение-описание, которое будет отправлено в description для обученной модели",
    )
    args = parser.parse_args()

    expr_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "default_experiment")
    registry_name = os.getenv("MLFLOW_REGISTRY_NAME", "default_registry")

    data_path = args.data
    model_alias = args.alias if not args.alias is None else "prod"
    message = args.message

    exp_id = init_experiment(expr_name)

    data = load_data(data_path)

    model, run_id = train(data=data, model=make_pipeline(), experiment_id=exp_id)

    register_model(
        model=model,
        registry_name=registry_name,
        run_id=run_id,
        alias=model_alias,
        message=message,
    )


if __name__ == "__main__":
    epath = Path(__file__).resolve().parent.parent / ".env"
    if epath.exists():
        load_dotenv(str(epath.resolve()))

    config = MLFLOW_CONFIG(
        os.getenv("MLFLOW_TRACKING_URI", None),
        os.getenv("MLFLOW_TRACKING_USERNAME", None),
        os.getenv("MLFLOW_TRACKING_PASSWORD", None),
        os.getenv("MLFLOW_S3_ENDPOINT_URL", None),
    )

    init_mlflow(config)

    main()
