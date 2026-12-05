````markdown
# 🔐 MLOps: Password Times Prediction

End-to-end MLOps решение для предсказания частоты (времени подбора) паролей. Проект демонстрирует полный цикл Continuous Training (CT): от поступления новых данных до бесшовного обновления ML-модели в продакшене (Zero-Downtime).

## 🚀 Ключевые возможности

- **Асинхронный запуск обучения**: FastAPI получает ссылку на новые данные и мгновенно отвечает `202 Accepted`, запуская пайплайн в GitLab CI.
- **Data Quality Gates**: Автоматическая проверка качества данных и дрейфа (Data Drift) через **Evidently**. Плохие данные не пропускаются в обучение.
- **Версионирование данных**: Тяжелые датасеты хранятся в Yandex Cloud (S3) и версионируются через **DVC**.
- **Model Registry**: Управление версиями моделей через **MLflow**. Использование алиасов (`prod`, `archive`) для безопасного переключения версий.
- **Hot-Reload**: Фоновый поток в приложении следит за MLflow и атомарно подменяет модель в оперативной памяти (без перезапуска контейнера и без даунтайма).

## 🏗 Архитектура

```text
[Клиент] 
   │ (POST /trigger с data_url)
   ▼
[FastAPI Сервис] ───(1. Скачивает данные, делает dvc commit)──► [Yandex S3]
   │ (2. Отправляет dvc.lock и запускает)
   ▼
[GitLab CI/CD Pipeline]
   ├── 3. dvc pull (скачивает данные из S3)
   ├── 4. Evidently Validation (Quality & Drift)
   ├── 5. Обучение модели (Scikit-learn)
   └── 6. MLflow log_model + alias "prod"
          │
          ▼
[FastAPI Сервис] ◄──(7. Фоновый поток замечает обновление alias "prod")
   │
   ▼
(POST /predict) ──► Выдает предсказания новой моделью
```

## 📂 Структура проекта

```text
.
├── app/                  # Исходный код FastAPI сервиса
│   ├── api/              # Эндпоинты (/predict, /trigger)
│   ├── services/         # ModelManager (hot-reload), TriggerPipeline
│   └── main.py           # Точка входа приложения
├── ml/                   # ML-модули
│   ├── data.py           # Загрузка и подготовка данных
│   ├── train.py          # Скрипт обучения модели
│   └── registry.py       # Работа с MLflow (сохранение, alias'ы)
├── validation/           # Data Quality Gates (Evidently)
│   ├── reports.py        # Пресеты проверок (Quality, Drift)
│   └── main.py           # Запуск валидации (возвращает exit code)
├── tests/                # Юнит и интеграционные тесты (Pytest)
├── dvc.yaml              # Описание стадий DVC пайплайна
├── .gitlab-ci.yml        # Конфигурация CI/CD пайплайна
├── requirements.txt      # Зависимости Python
└── Dockerfile            # Инструкция сборки Docker-образа
```

## 🛠 Стек технологий

- **ML/DS:** `scikit-learn`, `pandas`, `numpy`
- **API:** `FastAPI`, `uvicorn`, `pydantic`
- **MLOps:** `MLflow` (Model Registry), `DVC` (Data Versioning), `Evidently` (Data Drift & Quality)
- **Инфраструктура:** `GitLab CI/CD`, `Docker`, `Yandex Cloud (Object Storage)`, `Render` / `VPS`

## ⚙️ Как запустить локально

### 1. Подготовка окружения
```bash
python -m venv venv
source venv/bin/activate  # Для Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Переменные окружения (`.env`)
Создайте файл `.env` в корне проекта по примеру `.env.example`:
```env
# MLflow
MLFLOW_TRACKING_URI="https://your-mlflow-server.com"
MLFLOW_TRACKING_USERNAME="username"
MLFLOW_TRACKING_PASSWORD="password"
MLFLOW_REGISTRY_NAME="my-password-model"

# S3 (Yandex Cloud)
AWS_ACCESS_KEY_ID="your_key"
AWS_SECRET_ACCESS_KEY="your_secret"
MLFLOW_S3_ENDPOINT_URL="https://storage.yandexcloud.net"
DVC_S3_NAME="your-dvc-bucket"

# GitLab
GITLAB_URL="https://gitlab.com"
GITLAB_TOKEN="glpat-..."
GITLAB_PROJECT_ID="12345678"
GITLAB_TRIGGER_TOKEN="glptt-..."
```

### 3. Запуск сервиса
```bash
python -m uvicorn app.main:ml_app --host 0.0.0.0 --port 8000
```
После запуска Swagger доступен по адресу `http://localhost:8000/docs`.

## 📡 API Эндпоинты

### 1. Предсказание (`POST /predict`)
**Запрос:**
```json
{
  "Password": ["pass1", "p@ssw0rd!"]
}
```
**Ответ:**
```json
{
  "Times": [0.1, 0.85]
}
```

### 2. Запуск переобучения (`POST /trigger`)
**Запрос:**
```json
{
  "data_url": "https://s3.lab.karpov.courses/.../data.csv"
}
```
**Ответ:** `202 Accepted` (Мгновенный ответ, пайплайн запускается в фоне).

## 🛡 Особенности реализации
- **Синхронизация DVC в CI**: Для того чтобы GitLab CI использовал именно те данные, которые скачал FastAPI, сервис кодирует актуальный `dvc.lock` в Base64 и передает его в пайплайн через переменные окружения GitLab.
- **Защита от падения MLflow**: Если MLflow временно недоступен, сервис продолжает работать на последней удачно загруженной модели.
````
