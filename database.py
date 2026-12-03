import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).with_name("sentiment.db")

def connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL, sentiment TEXT NOT NULL,
                confidence REAL NOT NULL, model TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

def save_analysis(text, sentiment, confidence, model):
    with connect() as con:
        con.execute(
            "INSERT INTO analyses(text,sentiment,confidence,model) VALUES(?,?,?,?)",
            (text, sentiment, confidence, model)
        )

def get_history():
    with connect() as con:
        return con.execute(
            """SELECT id,text,sentiment,confidence,model,created_at
               FROM analyses ORDER BY id DESC"""
        ).fetchall()
