"""
ff_ingest.py
============
Step 2 of the Gherkin RAG pipeline.

Reads chunks.json (output of ff_scraper.py), generates embeddings,
and upserts everything into PostgreSQL with pgvector.

Usage:
    python ff_ingest.py --chunks ./chunks.json --steps ./step_index.json

Requirements:
    pip install openai psycopg2-binary pgvector python-dotenv

.env file:
    DATABASE_URL=postgresql://user:password@localhost:5432/gherkin_rag
    OPENROUTER_API_KEY=sk-or-...
    OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
    EMBEDDING_MODEL=openai/text-embedding-3-small
    EMBEDDING_BATCH_SIZE=50
"""

import os
import json
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import execute_values
import openai

load_dotenv()

DATABASE_URL        = os.getenv("DATABASE_URL")
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
BATCH_SIZE          = int(os.getenv("EMBEDDING_BATCH_SIZE", "50"))
VECTOR_DIM          = 1536  # text-embedding-3-small; change to 3072 for large

# OpenRouter is OpenAI-API-compatible — same SDK, different base_url + key
openai_client = openai.OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

-- Scenario-level chunks (primary RAG collection)
CREATE TABLE IF NOT EXISTS ff_chunks (
    id              TEXT PRIMARY KEY,
    text            TEXT NOT NULL,
    embedding       vector({dim}),

    -- metadata columns (for hybrid filtering)
    feature_name    TEXT,
    feature_file    TEXT,
    scenario_title  TEXT,
    scenario_type   TEXT,
    tags            TEXT[],
    step_types      TEXT[],
    entities        TEXT[],
    module          TEXT,
    complexity      TEXT,
    has_outline     BOOLEAN,
    line_number     INT,
    step_count      INT,
    background_included BOOLEAN,
    scraped_at      TIMESTAMPTZ,
    raw_steps       JSONB,
    background_steps JSONB,

    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

-- Step-level index (secondary collection)
CREATE TABLE IF NOT EXISTS ff_steps (
    id          TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    embedding   vector({dim}),

    keyword     TEXT,
    step_text   TEXT,
    source_feature TEXT,
    entities    TEXT[],
    module      TEXT,

    created_at  TIMESTAMPTZ DEFAULT now()
);

-- Indexes for fast hybrid retrieval
CREATE INDEX IF NOT EXISTS ff_chunks_embedding_idx
    ON ff_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX IF NOT EXISTS ff_steps_embedding_idx
    ON ff_steps USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX IF NOT EXISTS ff_chunks_module_idx ON ff_chunks (module);
CREATE INDEX IF NOT EXISTS ff_chunks_entities_idx ON ff_chunks USING gin (entities);
CREATE INDEX IF NOT EXISTS ff_chunks_tags_idx ON ff_chunks USING gin (tags);
CREATE INDEX IF NOT EXISTS ff_chunks_step_types_idx ON ff_chunks USING gin (step_types);
""".format(dim=VECTOR_DIM)


def setup_schema(conn):
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()
    print("Schema ready.")


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts using OpenAI embeddings API.
    Batches requests and handles rate limits with exponential backoff.
    """
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        retries = 0
        while True:
            try:
                response = openai_client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=batch,
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                print(f"  Embedded batch {i // BATCH_SIZE + 1} ({len(batch)} texts)")
                break
            except openai.RateLimitError:
                wait = 2 ** retries
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                retries += 1
                if retries > 5:
                    raise
    return all_embeddings


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_chunks(conn, chunks: list[dict]):
    """
    Upsert scenario chunks with embeddings into ff_chunks table.
    Uses ON CONFLICT DO UPDATE so re-running is safe (idempotent).
    """
    print(f"\nEmbedding {len(chunks)} scenario chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        m = chunk["metadata"]
        rows.append((
            chunk["id"],
            chunk["text"],
            embedding,
            m.get("feature_name"),
            m.get("feature_file"),
            m.get("scenario_title"),
            m.get("scenario_type"),
            m.get("tags", []),
            m.get("step_types", []),
            m.get("entities", []),
            m.get("module"),
            m.get("complexity"),
            m.get("has_outline", False),
            m.get("line_number"),
            m.get("step_count"),
            m.get("background_included", False),
            m.get("scraped_at"),
            json.dumps(chunk.get("raw_steps", [])),
            json.dumps(chunk.get("background_steps", [])),
        ))

    upsert_sql = """
        INSERT INTO ff_chunks (
            id, text, embedding,
            feature_name, feature_file, scenario_title, scenario_type,
            tags, step_types, entities, module, complexity, has_outline,
            line_number, step_count, background_included, scraped_at,
            raw_steps, background_steps
        ) VALUES %s
        ON CONFLICT (id) DO UPDATE SET
            text = EXCLUDED.text,
            embedding = EXCLUDED.embedding,
            scenario_title = EXCLUDED.scenario_title,
            tags = EXCLUDED.tags,
            entities = EXCLUDED.entities,
            updated_at = now()
    """

    with conn.cursor() as cur:
        execute_values(cur, upsert_sql, rows, template="""(
            %s, %s, %s::vector,
            %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s::jsonb, %s::jsonb
        )""")
    conn.commit()
    print(f"Upserted {len(rows)} chunks into ff_chunks.")


def ingest_steps(conn, steps: list[dict]):
    """
    Upsert individual steps into ff_steps table.
    """
    print(f"\nEmbedding {len(steps)} step entries...")
    texts = [s["text"] for s in steps]
    embeddings = embed_texts(texts)

    rows = []
    for step, embedding in zip(steps, embeddings):
        m = step["metadata"]
        rows.append((
            step["id"],
            step["text"],
            embedding,
            m.get("keyword"),
            m.get("step_text"),
            m.get("source_feature"),
            m.get("entities", []),
            m.get("module"),
        ))

    upsert_sql = """
        INSERT INTO ff_steps (
            id, text, embedding,
            keyword, step_text, source_feature, entities, module
        ) VALUES %s
        ON CONFLICT (id) DO UPDATE SET
            text = EXCLUDED.text,
            embedding = EXCLUDED.embedding
    """

    with conn.cursor() as cur:
        execute_values(cur, upsert_sql, rows, template="""(
            %s, %s, %s::vector,
            %s, %s, %s, %s, %s
        )""")
    conn.commit()
    print(f"Upserted {len(rows)} steps into ff_steps.")


# ---------------------------------------------------------------------------
# Retrieval helpers (used by the API layer later)
# ---------------------------------------------------------------------------

RETRIEVAL_SQL = """
WITH filtered AS (
    SELECT id, text, scenario_title, feature_name, feature_file,
           tags, entities, module, complexity, step_types, raw_steps, background_steps,
           1 - (embedding <=> %s::vector) AS similarity
    FROM ff_chunks
    WHERE 1=1
    {entity_filter}
    {module_filter}
    {tag_filter}
)
SELECT * FROM filtered
WHERE similarity > %s
ORDER BY similarity DESC
LIMIT %s;
"""


def retrieve_chunks(
    conn,
    query_embedding: list[float],
    entity_keywords: list[str] | None = None,
    module: str | None = None,
    tags: list[str] | None = None,
    similarity_threshold: float = 0.35,
    top_k: int = 8,
) -> list[dict]:
    """
    Two-stage hybrid retrieval:
    1. Filter by entity keywords / module / tags (metadata pre-filter)
    2. Rank by cosine similarity
    """
    entity_filter = ""
    module_filter = ""
    tag_filter = ""

    params: list = [query_embedding]

    if entity_keywords:
        entity_filter = "AND entities && %s::text[]"
        params.append(entity_keywords)
    if module:
        module_filter = "AND module = %s"
        params.append(module)
    if tags:
        tag_filter = "AND tags && %s::text[]"
        params.append(tags)

    params += [similarity_threshold, top_k]

    sql = RETRIEVAL_SQL.format(
        entity_filter=entity_filter,
        module_filter=module_filter,
        tag_filter=tag_filter,
    )

    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [desc[0] for desc in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]

    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest Gherkin chunks into pgvector")
    parser.add_argument("--chunks", default="chunks.json")
    parser.add_argument("--steps", default="step_index.json")
    parser.add_argument("--schema-only", action="store_true",
                        help="Only create schema, skip ingestion")
    args = parser.parse_args()

    if not DATABASE_URL:
        raise SystemExit("ERROR: DATABASE_URL not set. Check your .env file.")
    if not OPENROUTER_API_KEY and not args.schema_only:
        raise SystemExit("ERROR: OPENROUTER_API_KEY not set. Check your .env file.")

    conn = psycopg2.connect(DATABASE_URL)
    setup_schema(conn)

    if args.schema_only:
        print("Schema created. Exiting.")
        conn.close()
        return

    # Ingest scenario chunks
    chunks_path = Path(args.chunks)
    if chunks_path.exists():
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        ingest_chunks(conn, chunks)
    else:
        print(f"Chunks file not found: {chunks_path}")

    # Ingest step index
    steps_path = Path(args.steps)
    if steps_path.exists():
        steps = json.loads(steps_path.read_text(encoding="utf-8"))
        ingest_steps(conn, steps)
    else:
        print(f"Steps file not found: {steps_path}")

    conn.close()
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
