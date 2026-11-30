#!/usr/bin/env bash
set -euo pipefail

echo "⚙️ Настройка окружения DVC..."

# 1. Добавляем (или перезаписываем) remote
dvc remote add -d -f yandex-s3 "s3://$DVC_S3_NAME"

# 2. Настраиваем секреты и параметры подключения
dvc remote modify --local yandex-s3 access_key_id "$DVC_ID"
dvc remote modify --local yandex-s3 secret_access_key "$DVC_KEY"
dvc remote modify --local yandex-s3 endpointurl "$DVC_ENDPOINT_URL"
dvc remote modify --local yandex-s3 region "$DVC_REGION"

echo "✅ Окружение DVC настроено!"