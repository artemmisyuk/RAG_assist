FROM python:3.11-slim

WORKDIR /app

# Установка системных зависимостей для сборки, работы с документами и компиляции Rust (для tiktoken)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libffi-dev \
    curl \
    cargo \
    rustc \
    && rm -rf /var/lib/apt/lists/*

# Копирование зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download en_core_web_sm

# Копирование исходного кода проекта
COPY . .

# Создание необходимых папок для данных, базы векторов и датасета
RUN mkdir -p chroma_db dataset data

# Запуск Telegram-бота
CMD ["python", "bot.py"]

