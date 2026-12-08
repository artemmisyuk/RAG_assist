from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from spliter import chunks
import os

# 1. Создаем "эмбеддер" на основе Ollama
# Убедитесь, что модель nomic-embed-text загружена: ollama pull nomic-embed-text
embeddings = OllamaEmbeddings(model="bge-m3", base_url="")

# 2. Создаем векторное хранилище FAISS из наших чанков
# Эта строка выполняет всю работу: эмбеддинг каждого чанка и построение индекса
if not os.path.exists("./chroma_db"):
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
else:
    vectorstore = Chroma(persist_directory="./chroma_db",
    embedding_function=embeddings)

print("Векторное хранилище Chroma успешно создано.")
# Опционально: можно сохранить индекс на диск, чтобы не пересчитывать при каждом запуске
# vectorstore.save_local("faiss_index")