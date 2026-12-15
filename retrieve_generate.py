
import re

def markdown_to_telegram_html(text: str) -> str:
    """Полная конвертация Markdown разметки в Telegram HTML теги."""
    if not text:
        return ""
        
    # 1. Блоки кода ```code``` -> <pre>code</pre>
    text = re.sub(r"```[a-zA-Z]*\n(.*?)\n```", r"<pre>\1</pre>", text, flags=re.DOTALL)
    text = re.sub(r"```(.*?)```", r"<pre>\1</pre>", text, flags=re.DOTALL)

    # 2. Заголовки # H1, ## H2, ### H3 и т.д. -> <b>Заголовок</b>
    text = re.sub(r"^#{1,6}\s+(.*?)$", r"<b>\1</b>", text, flags=re.MULTILINE)

    # 3. Цитаты > text -> <blockquote>text</blockquote>
    text = re.sub(r"^>\s+(.*?)$", r"<blockquote>\1</blockquote>", text, flags=re.MULTILINE)

    # 4. Жирный текст ** или __ -> <b>...</b>
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.*?)__", r"<b>\1</b>", text)

    # 5. Курсив * или _ -> <i>...</i>
    text = re.sub(r"(?<!\w)\*(?!\s)(.*?)(?<!\s)\*(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.*?)(?<!\s)_(?!\w)", r"<i>\1</i>", text)

    # 6. Инлайн код `code` -> <code>code</code>
    text = re.sub(r"`(.*?)`", r"<code>\1</code>", text)

    # 7. Маркеры списков - или * в начале строки -> •
    text = re.sub(r"^[\-\*]\s+", r"• ", text, flags=re.MULTILINE)

    return text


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
    sources_dict = {}

    for doc in retrieved_docs:
        source_name = os.path.basename(doc.metadata.get("source", "Неизвестный файл"))
        page = doc.metadata.get("page", doc.metadata.get("page_number", None))
        
        if source_name not in sources_dict:
            sources_dict[source_name] = set()
            
        if page is not None:
            try:
                page_num = int(page) + 1  # приведение к 1-based нумерации страниц
                sources_dict[source_name].add(str(page_num))
            except ValueError:
                sources_dict[source_name].add(str(page))

        doc_contexts.append(f"[{source_name}]:\n{doc.page_content}")

    context = "\n\n".join(doc_contexts)

    formatted_sources = []
    for src_name, pages in sources_dict.items():
        if pages:
            try:
                sorted_pages = sorted(list(pages), key=int)
            except ValueError:
                sorted_pages = sorted(list(pages))
            pages_str = ", ".join(sorted_pages)
            formatted_sources.append(f"{src_name} (стр. {pages_str})")
        else:
            formatted_sources.append(src_name)

    sources_str = ", ".join(formatted_sources)

    prompt = f"""Ты - профессиональный корпоративный AI-ассистент в Telegram по работе с документацией. 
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
        if sources_dict:
            sources_list = sources_str
            answer_text += f"\n\n📄 <b>Источники</b>: {sources_list}"

        # Сохраняем запрос и ответ в память
        add_message_to_memory(user_id, "user", question)
        add_message_to_memory(user_id, "assistant", answer_text)

        answer_text = markdown_to_telegram_html(answer_text)
        return answer_text
    except Exception as e:
        return f"Произошла ошибка при обращении к LLM: {str(e)}"

