from langchain_text_splitters import RecursiveCharacterTextSplitter
from loader import documents

# Сплитинг по токенам (tiktoken) согласно требованию пользователя
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",  # Стандартный энкодинг для современных моделей (OpenAI/Gemini совместимый)
    chunk_size=500,               # Размер чанка в токенах (~500 токенов)
    chunk_overlap=50              # Перекрытие чанков в токенах
)

chunks = text_splitter.split_documents(documents)
print(f"Создано чанков (по токенам): {len(chunks)}")
