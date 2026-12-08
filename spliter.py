from langchain_text_splitters import RecursiveCharacterTextSplitter
from loader import documents

# Согласно вашему плану: размер 400-512, перекрытие ~10-20%
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,          # Примерно 500 символов
    chunk_overlap=150,        # 10% от размера чанка
    length_function=len,     # Измеряем в символах
    separators=["\n\n", "\n", " ", ""] # Стандартный набор разделителей
)

chunks = text_splitter.split_documents(documents)
print(f"Создано чанков: {len(chunks)}")