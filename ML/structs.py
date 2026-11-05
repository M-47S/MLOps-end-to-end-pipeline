from typing import Protocol, TypedDict
from dataclasses import dataclass

class Model(Protocol):
    def fit(self, X, y): pass
    def predict(self, X, y): pass
    def predict_proba(self, X): pass
    def get_params(): pass

@dataclass
class MLFLOW_CONFIG:
    TRACKING_URI: str | None
    TRACKING_USERNAME: str | None
    TRACKING_PASSWORD: str | None
    S3_ENDPOINT_URL: str | None