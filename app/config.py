from dataclasses import dataclass
from os import getenv
from typing import Dict
from dotenv import load_dotenv
from pathlib import Path

env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    load_dotenv(str(env_file))

MLFLOW_CONFIG: Dict = {
    "TRACKING_URI": getenv("MLFLOW_TRACKING_URI", None),
    "REGISTRY_NAME": getenv("MLFLOW_REGISTRY_NAME", None),
    "TRACKING_USERNAME": getenv("MLFLOW_TRACKING_USERNAME", None),
    "TRACKING_PASSWORD": getenv("MLFLOW_TRACKING_PASSWORD", None),
    "ACCESS_KEY_ID": getenv("AWS_ACCESS_KEY_ID", None),
    "SECRET_ACCESS_KEY": getenv("AWS_SECRET_ACCESS_KEY", None),
    "S3_ENDPOINT_URL": getenv("MLFLOW_S3_ENDPOINT_URL", None)
} 

GITLAB_CONFIG: Dict = {
    "URL": getenv("GITLAB_URL", None),
    "TOKEN": getenv("GITLAB_TOKEN", None),
    "PROJECT": getenv("GITLAB_PROJECT_ID", None),
    "TRIGGER": getenv("GITLAB_TRIGGER_TOKEN", None),
}