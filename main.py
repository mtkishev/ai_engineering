from enum import StrEnum
import os
import sys
from pathlib import Path
from google import genai
from google.genai import types
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768

DATABASE_URL = os.environ["DATABASE_URL"]


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS,
            ),
        )

    return [embedding.values for embedding in response.embeddings]


def index_documents():
    paths = sorted(p for p in (BASE_DIR / "data" / "docs").glob("*") if p.is_file())
    doc_texts = [path.read_text(encoding="utf-8") for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)

        register_vector(conn)

        vectors = embed(doc_texts, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

        for text, vector in zip(doc_texts, vectors):
            conn.execute(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                (text, Vector(vector)),
            )


def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(
            embed([question], EmbeddingTaskType.RETRIEVAL_QUERY)[0]
        )

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        ).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите запрос (exit для выхода): ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        for doc_id, content, distance in search(question):
            print(f"ID: {doc_id} | Distance: {distance:.4f}")
            print(content)
            print("_______________")


if __name__ == "__main__":
    main()