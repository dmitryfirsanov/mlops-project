# Описание задачи

Обучение модели, которая прогнозирует цену по характеристикам и местоположению объявления. Для оценки на отложенной выборке используются MAE, RMSE и R^2.

## Данные

Датасет расположен в S3. Целевой столбец — `price`. Модель использует числовые характеристики и категории жилья, а разделение выборки выполняется по `listing_id`.

## Настройка S3

Создайте файл `.env` в корне проекта с такими настройками и укажите свои данные.

```dotenv
AWS_ACCESS_KEY_ID=<идентификатор ключа>
AWS_SECRET_ACCESS_KEY=<секретный ключ>
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/train.csv
```

## Структура проекта

- `notebooks/` — ноутбуки для обучения, сборки sklearn Pipeline и сравнения экспериментов.
- `src/` — Python-код обучения и API.
- `tests/` — тесты на pytest.
- `Dockerfile.train`, `Dockerfile.api` и `compose.yaml` — образы и сервисы обучения и API.

### Обучение модели

Из корня репозитория создайте окружение и установите зависимости.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

После настройки `.env` запустите Jupyter.

```bash
python -m notebook notebooks/01_training.ipynb
```

Выполните все ячейки сверху вниз. Ноутбук загрузит датасет из S3, обучит случайный лес и выведет MAE, RMSE и R^2 на тестовой выборке.

### Воспроизводимый sklearn Pipeline

После установки зависимостей и настройки `.env` запустите второй ноутбук из корня проекта.

```bash
python -m notebook notebooks/02_pipeline.ipynb
```

Ноутбук обучит предобработку и случайный лес в одном Pipeline, сохранит его в `artifacts/model.pkl` и проверит, что прогнозы на тестовой выборке совпадают после загрузки артефакта.

### Пакетное обучение в Docker

Запустите Docker, настройте `.env` по инструкции выше и выполните из корня проекта.

```bash
docker compose up --build --exit-code-from train train
```

Сервис `train` читает CSV из S3, обучает Pipeline, выводит метрики и завершает работу. При успешном завершении код выхода равен нулю, а `model.pkl` остаётся в именованном томе `model-artifacts` по пути `/artifacts/model.pkl`. Compose передаёт переменные из `.env` контейнеру при запуске.

### Обучение и запуск API

После настройки `.env` запустите оба сервиса из корня проекта.

```bash
docker compose up --build
```

Сначала `train` обучает модель и сохраняет её в том `model-artifacts`. Если обучение завершается с кодом 0, запускается `api` и один раз загружает `model.pkl` из того же тома. Документация API открывается по адресу [http://localhost:8000/docs](http://localhost:8000/docs).

Из другого терминала отправьте запрос.

```bash
curl --fail-with-body http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 55.75,
    "longitude": 37.61,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Центр",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ содержит прогноз цены в поле `prediction`. Поля `latitude`, `longitude` и `accommodates` обязательны. Остальные признаки можно передать как `null` или опустить.

### Сравнение запусков в MLflow

Установите зависимости из `requirements.txt`, настройте `.env` для S3 и выполните все ячейки ноутбука.

```bash
python -m notebook notebooks/03_mlflow.ipynb
```

Ноутбук обучает два варианта Pipeline с разными параметрами случайного леса и сравнивает MAE, RMSE и R^2 на общей тестовой выборке. Метаданные запусков и модели сохраняются локально в `artifacts/mlflow/`. В конце ноутбука выводится сравнение текущих запусков.

### Тестирование

Установите зависимости из `requirements.txt` и выполните из корня проекта.

```bash
pytest
```

Тесты подменяют S3-клиент, обучают небольшой Pipeline на трёх примерах и проверяют `POST /predict` через FastAPI TestClient. Файлы моделей создаются во временной директории pytest. Для запуска достаточно локального Python-окружения.
