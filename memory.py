
def ensure_str(content) -> str:
    if isinstance(content, list):
        return "".join([item.get("text", str(item)) if isinstance(item, dict) else str(item) for item in content])
    return str(content)
import time
import tiktoken
from config import MAX_HISTORY_TOKENS, INACTIVITY_TIMEOUT_MINUTES, GOOGLE_API_KEY, LLM_MODEL
from langchain_google_genai import ChatGoogleGenerativeAI
from database import save_session_to_db, load_session_from_db

# Токенизатор для подсчета токенов
enc = tiktoken.get_encoding("cl100k_base")

# LLM для суммаризации
summary_llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.0
)

# RAM хранилище сессий: { user_id: { "messages": [...], "summary": "...", "last_active": timestamp } }
RAM_SESSIONS = {}

def count_tokens(text: str) -> int:
    return len(enc.encode(text))

def get_session(user_id: int) -> dict:
    now = time.time()
    if user_id not in RAM_SESSIONS:
        # Пробуем загрузить из БД, если сессии нет в RAM
        db_summary = load_session_from_db(user_id)
        RAM_SESSIONS[user_id] = {
            "messages": [],
            "summary": db_summary,
            "last_active": now
        }
    else:
        session = RAM_SESSIONS[user_id]
        # Проверяем таймаут неактивности
        elapsed_minutes = (now - session["last_active"]) / 60
        if elapsed_minutes > INACTIVITY_TIMEOUT_MINUTES:
            # Превышен таймаут: суммаризируем и сохраняем в БД
            summarize_session(user_id)
            save_session_to_db(user_id, RAM_SESSIONS[user_id]["summary"])
            # Очищаем оперативную память сессии
            RAM_SESSIONS[user_id]["messages"] = []
        
        session["last_active"] = now

    return RAM_SESSIONS[user_id]

def summarize_session(user_id: int):
    session = RAM_SESSIONS.get(user_id)
    if not session or not session["messages"]:
        return

    # Собираем все сообщения в текст
    convo_text = "\n".join([f"{m['role']}: {m['content']}" for m in session["messages"]])
    existing_summary = session.get("summary", "")

    prompt = f"""Суммаризируй следующий диалог с пользователем, сохранив все ключевые факты, вопросы и ответы. 
Предыдущее резюме (если есть): {existing_summary}

Новый диалог:
{convo_text}

Выдай обновленное краткое резюме диалога (на русском языке):"""

    try:
        res = summary_llm.invoke(prompt)
        session["summary"] = res.content.strip()
        # Очищаем старые сообщения, оставляя только последние 2 для плавности
        session["messages"] = session["messages"][-2:]
    except Exception as e:
        print(f"Ошибка при суммаризации сессии: {e}")

def add_message_to_memory(user_id: int, role: str, content: str):
    session = get_session(user_id)
    session["messages"].append({"role": role, "content": content})
    session["last_active"] = time.time()

    # Считаем токены всех сообщений в RAM
    total_text = " ".join([ensure_str(m["content"]) for m in session["messages"]]) + " " + session.get("summary", "")
    tokens = count_tokens(total_text)

    # Если превышен лимит токенов в RAM, запускаем суммаризацию
    if tokens > MAX_HISTORY_TOKENS:
        summarize_session(user_id)

def get_memory_context(user_id: int) -> str:
    session = get_session(user_id)
    summary = session.get("summary", "")
    messages = session.get("messages", [])

    context_str = ""
    if summary:
        context_str += f"[Предыдущий контекст беседы (Саммари)]:\n{summary}\n\n"
    
    if messages:
        context_str += "[Недавние сообщения]:\n"
        for m in messages:
            role_name = "Пользователь" if m["role"] == "user" else "Ассистент"
            context_str += f"{role_name}: {m['content']}\n"

    return context_str
