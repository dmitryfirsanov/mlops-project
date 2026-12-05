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
- `Dockerfile.train` и `compose.yaml` — образ и сервис пакетного обучения.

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
