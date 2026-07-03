import os
import psycopg2
from langchain_groq import ChatGroq
from groq import Groq

DB_CONFIG = {
    "host":     os.environ.get("DB_HOST", "localhost"),
    "port":     int(os.environ.get("DB_PORT", 5439)),
    "dbname":   os.environ.get("DB_NAME", "gevensoft_ia"),
    "user":     os.environ.get("DB_USER", "ia_readonly"),
    "password": os.environ["DB_PASSWORD"],
}

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
MODELO_GROQ  = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

BREVO_API_KEY      = os.environ["BREVO_API_KEY"]
BREVO_SENDER_NAME  = os.environ.get("BREVO_SENDER_NAME", "Bot")
BREVO_SENDER_EMAIL = os.environ["BREVO_SENDER_EMAIL"]

LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST       = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")


groq_audio_client = Groq(api_key=GROQ_API_KEY)


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def get_llm(admin: bool = False):
    return ChatGroq(model=MODELO_GROQ, api_key=GROQ_API_KEY, temperature=0)
