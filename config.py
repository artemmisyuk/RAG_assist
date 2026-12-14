import os
from dotenv import load_dotenv

load_dotenv()

# API Keys & Tokens
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ADMIN_TELEGRAM_ID = int(os.getenv("ADMIN_TELEGRAM_ID", "0"))

# LLM & Embedding Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# Memory Settings
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "3000"))
INACTIVITY_TIMEOUT_MINUTES = int(os.getenv("INACTIVITY_TIMEOUT_MINUTES", "30"))
SUMMARY_TARGET_TOKENS = int(os.getenv("SUMMARY_TARGET_TOKENS", "500"))

# Paths
DATASET_PATH = os.getenv("DATASET_PATH", "./dataset")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/chat_history.db")
