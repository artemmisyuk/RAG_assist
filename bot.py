import asyncio
import logging
import os
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import Command
from config import TELEGRAM_BOT_TOKEN, ADMIN_TELEGRAM_ID, DATASET_PATH
from retrieve_generate import answer_question
from loader import load_documents
from spliter import chunks
from embed_store import vectorstore, embeddings
import socket
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
import retrieve_generate
from memory import RAM_SESSIONS

logging.basicConfig(level=logging.INFO)

if not TELEGRAM_BOT_TOKEN:
    print("Внимание: TELEGRAM_BOT_TOKEN не задан в переменных окружения (.env)")

bot = None
dp = Dispatcher()


def is_admin(user_id: int) -> bool:
    """Проверка, является ли пользователь администратором (если ADMIN_TELEGRAM_ID не 0)."""
    if ADMIN_TELEGRAM_ID == 0:
        return True  # Если не задан, доступ разрешен всем (или только владельцу)
    return user_id == ADMIN_TELEGRAM_ID


@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    if not is_admin(message.from_user.id):
        await message.answer("⛔ У вас нет доступа к этому боту.")
        return
    await message.answer(
        "👋 Привет! Я ваш RAG-ассистент по документации (с поддержкой RAM-памяти и цитирования).\n\n"
        "• Отправьте мне документ (`.pdf`, `.docx`, `.xlsx`, `.xls`), и я добавлю его в базу знаний.\n"
        "• Задайте вопрос по документам, и я отвечу с указанием источников."
    )


@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    if not is_admin(message.from_user.id):
        return
    await message.answer(
        "📖 Справка:\n\n"
        "1. Загружайте файлы напрямую в чат.\n"
        "2. Задавайте вопросы в свободной форме (история диалога сохраняется в сессии).\n"
        "3. Команда /clear — сбросить текущую историю диалога."
    )


@dp.message(Command("clear"))
async def cmd_clear(message: types.Message):
    if not is_admin(message.from_user.id):
        return
    user_id = message.from_user.id
    if user_id in RAM_SESSIONS:
        RAM_SESSIONS[user_id]["messages"] = []
        RAM_SESSIONS[user_id]["summary"] = ""
    await message.answer("🧹 История текущего диалога очищена.")


@dp.message(F.document)
async def handle_document(message: types.Message):
    """Обработка загруженных документов администратором напрямую в чат."""
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Загрузка документов доступна только администратору.")
        return

    document = message.document
    file_name = document.file_name
    file_ext = os.path.splitext(file_name)[1].lower()

    if file_ext not in [".pdf", ".docx", ".xlsx", ".xls"]:
        await message.answer("❌ Поддерживаются только форматы: PDF, DOCX, XLSX, XLS.")
        return

    os.makedirs(DATASET_PATH, exist_ok=True)
    file_path = os.path.join(DATASET_PATH, file_name)

    await message.answer(f"📥 Получен файл `{file_name}`. Загружаю и индексирую...")

    try:
        file_info = await bot.get_file(document.file_id)
        await bot.download_file(file_info.file_path, destination=file_path)

        # Переиндексация документов на лету
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, reindex_knowledge_base)

        await message.answer(f"✅ Файл `{file_name}` успешно добавлен и проиндексирован!")
    except Exception as e:
        await message.answer(f"❌ Ошибка при обработке файла: {str(e)}")


def reindex_knowledge_base():
    """Динамическое обновление базы знаний и ретриверов."""
    import loader
    import spliter
    import embed_store

    loader.documents = loader.load_documents()
    spliter.chunks = spliter.text_splitter.split_documents(loader.documents)

    # Обновляем векторную базу
    global vectorstore
    vectorstore = embed_store.vectorstore = embed_store.Chroma.from_documents(
        spliter.chunks,
        embed_store.embeddings,
        persist_directory=embed_store.CHROMA_DB_PATH
    )

    # Обновляем гибридный ретривер
    if spliter.chunks:
        retrieve_generate.bm25_retriever = BM25Retriever.from_documents(spliter.chunks)
        retrieve_generate.bm25_retriever.k = 5
        retrieve_generate.hybrid_retriever = EnsembleRetriever(
            retrievers=[retrieve_generate.bm25_retriever, vectorstore.as_retriever(search_kwargs={"k": 5})],
            weights=[0.4, 0.6]
        )


@dp.message(F.text)
async def handle_message(message: types.Message):
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Доступ ограничен.")
        return

    user_query = message.text.strip()
    if not user_query:
        return

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")

    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(
        None, answer_question, message.from_user.id, user_query
    )

    if len(response_text) > 4000:
        for x in range(0, len(response_text), 4000):
            await message.answer(response_text[x:x+4000], parse_mode="HTML")
    else:
        await message.answer(response_text, parse_mode="HTML")


async def main():
    global bot
    if not TELEGRAM_BOT_TOKEN:
        print("Ошибка: Невозможно запустить бота без TELEGRAM_BOT_TOKEN.")
        return
    from aiogram.client.session.aiohttp import AiohttpSession
    import socket
    class IPv4AiohttpSession(AiohttpSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._connector_init['family'] = socket.AF_INET
    session = IPv4AiohttpSession()
    bot = Bot(token=TELEGRAM_BOT_TOKEN, session=session)
    print("Бот запущен и готов к работе...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        print("Бот остановлен.")

