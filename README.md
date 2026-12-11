# RAG-ассистент по документации (Telegram Bot)

Профессиональное RAG-приложение для ответов по внутренней документации (поддерживает форматы **PDF, DOCX, Excel**), оптимизированное для работы на сервере с ограниченными ресурсами (**2 GB RAM, 2 vCPU, 20 GB SSD**).

## Архитектура
- **Серверная часть**: Python, `aiogram 3.x` (Telegram бот).
- **Поиск и индексация**: LangChain, гибридный поиск (`BM25` + Векторный поиск `Chroma`).
- **Нейросети (вне сервера по API)**:
  - Эмбеддинг документов: Google Gemini (`text-embedding-004`) — 0 нагрузки на RAM сервера.
  - Генерация ответов: Google Gemini (`gemini-2.5-flash`).
- **Нагрузка на RAM**: ~150–300 МБ (базовый Python + Chroma индекс), что идеально подходит для сервера 2 ГБ RAM.

---

## Установка и запуск

1. **Клонируйте репозиторий и активируйте виртуальное окружение**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt # или установите зависимости
   ```

2. **Настройте переменные окружения**:
   Скопируйте `.env.example` в `.env` и заполните вашими ключами:
   ```bash
   cp .env.example .env
   ```
   Укажите:
   - `GOOGLE_API_KEY` (ваш ключ от Google Gemini API)
   - `TELEGRAM_BOT_TOKEN` (токен вашего Telegram-бота от @BotFather)

3. **Добавьте документы**:
   Поместите ваши файлы (`.pdf`, `.docx`, `.xlsx`, `.xls`) в папку `./dataset/`.

4. **Запустите бота**:
   ```bash
   source .venv/bin/activate
   python bot.py
   ```

---

## Деплой на production-сервер (Systemd)

Чтобы бот работал в фоновом режиме и автоматически перезагружался при перезагрузке сервера:

1. Создайте systemd-сервис:
   ```bash
   sudo nano /etc/systemd/system/rag_bot.service
   ```
2. Вставьте конфигурацию:
   ```ini
   [Unit]
   Description=Telegram RAG Assistant Bot
   After=network.target

   [Service]
   Type=simple
   User=mart
   WorkingDirectory=/home/mart/PycharmProjects/RAG_assist
   ExecStart=/home/mart/PycharmProjects/RAG_assist/.venv/bin/python /home/mart/PycharmProjects/RAG_assist/bot.py
   Restart=always
   RestartSec=10

   [Install]
   WantedBy=multi-user.target
   ```
3. Запустите сервис:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable rag_bot
   sudo systemctl start rag_bot
   ```
