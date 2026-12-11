import sqlite3
import os
from config import SQLITE_DB_PATH

def init_db():
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            user_id INTEGER,
            summary TEXT,
            last_active TIMESTAMP,
            PRIMARY KEY (user_id)
        )
    """)
    conn.commit()
    conn.close()

def save_session_to_db(user_id: int, summary: str):
    init_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO chat_sessions (user_id, summary, last_active)
        VALUES (?, ?, datetime('now'))
    """, (user_id, summary))
    conn.commit()
    conn.close()

def load_session_from_db(user_id: int) -> str:
    init_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT summary FROM chat_sessions WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else ""

# Инициализируем БД при импорте
init_db()
