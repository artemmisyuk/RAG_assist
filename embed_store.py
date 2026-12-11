import os
from config import GOOGLE_API_KEY, EMBEDDING_MODEL, CHROMA_DB_PATH
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from spliter import chunks

# 1. Используем эмбеддинги от Google по API (0 нагрузки на RAM сервера)
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY
)

# 2. Создаем или загружаем векторное хранилище Chroma
if not os.path.exists(CHROMA_DB_PATH):
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DB_PATH)
else:
    vectorstore = Chroma(persist_directory=CHROMA_DB_PATH,
                         embedding_function=embeddings)

print("Векторное хранилище Chroma успешно создано/загружено.")

