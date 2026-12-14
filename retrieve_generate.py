import os
from config import GOOGLE_API_KEY, LLM_MODEL
from embed_store import vectorstore
from langchain_google_genai import ChatGoogleGenerativeAI
from spliter import chunks
from langchain_community.retrievers import BM25Retriever
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever
from memory import add_message_to_memory, get_memory_context

# 1. Настраиваем LLM
llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    google_api_key=GOOGLE_API_KEY
)

# 2. Инициализируем гибридный поиск (BM25 + Vector)
bm25_retriever = BM25Retriever.from_documents(chunks) if chunks else None
if bm25_retriever:
    bm25_retriever.k = 5

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

if bm25_retriever:
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]
    )
else:
    hybrid_retriever = vector_retriever


def answer_question(user_id: int, question: str) -> str:
    """Функция для поиска контекста, учета памяти, генерации ответа и цитирования источников."""
    if not chunks:
        return "В базе данных пока нет загруженных документов. Пожалуйста, добавьте документы."

    # Получаем историю диалога из умной памяти
    history_context = get_memory_context(user_id)

    # Ищем релевантный контекст в документах
    retrieved_docs = hybrid_retriever.invoke(question)
    
    doc_contexts = []
    sources = set()

    for doc in retrieved_docs:
        source_name = os.path.basename(doc.metadata.get("source", "Неизвестный файл"))
        page = doc.metadata.get("page", doc.metadata.get("page_number", ""))
        source_str = f"{source_name} (стр. {page})" if page else source_name
        sources.add(source_str)
        doc_contexts.append(f"[{source_str}]:\n{doc.page_content}")

    context = "\n\n".join(doc_contexts)

    prompt = f"""Ты - профессиональный корпоративный AI-ассистент по работе с документацией. 
Ответь на вопрос пользователя, используя историю диалога и предоставленный контекст из документов.

{history_context}

[Контекст из документов]:
{context}

ИНСТРУКЦИЯ:
1. Отвечай точно, структурировано и профессионально.
2. Если в контексте нет информации для ответа, честно скажи об этом.
3. Обязательно учитывай историю предыдущей беседы, если вопрос является уточняющим.

Вопрос: {question}
"""

    try:
        response = llm.invoke(prompt)
        answer_text = response.content
        if isinstance(answer_text, list):
            answer_text = "".join([item.get("text", str(item)) if isinstance(item, dict) else str(item) for item in answer_text])
        else:
            answer_text = str(answer_text)

        # Добавляем источники в конец ответа, если они найдены
        if sources:
            sources_list = ", ".join(sources)
            answer_text += f"\n\n📄 **Источники**: {sources_list}"

        # Сохраняем запрос и ответ в память
        add_message_to_memory(user_id, "user", question)
        add_message_to_memory(user_id, "assistant", answer_text)

        return answer_text
    except Exception as e:
        return f"Произошла ошибка при обращении к LLM: {str(e)}"

