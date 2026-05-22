# 🥒 Gherkin RAG Generator

AI-powered BDD feature file generation. Scrapes your existing `.feature` files,
embeds them into **pgvector**, and uses **RAG + GPT** to generate new, consistent
Gherkin scenarios that reuse your team's existing step phrasings.

---

## Architecture

```
.feature files
     │
     ▼
ff_scraper.py          ← Part 1: Parse → structured JSON chunks
     │
     ▼
chunks.json + step_index.json
     │
     ▼
ff_ingest.py           ← Part 2: Embed (OpenAI) → upsert into pgvector
     │
     ▼
PostgreSQL + pgvector (ff_chunks, ff_steps tables)
     │
     ▼
GherkinRagController.cs  ← ASP.NET Core 8 API (POST /api/gherkin/generate)
     │
     ▼
index.html             ← Part 3: React-style UI → prompt → copy Gherkin output
```

---

## Quick Start

### Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| PostgreSQL | 15+ with `pgvector` extension |
| .NET SDK | 8.0+ |
| OpenAI API key | Any tier |

---

### Step 1 — Python environment

```bash
cd rag-fector
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Copy and fill in your credentials:

```bash
copy .env.example .env
# Edit .env with your DATABASE_URL and OPENAI_API_KEY
```

---

### Step 2 — Set up PostgreSQL + pgvector

```sql
-- Run in psql or pgAdmin:
CREATE DATABASE gherkin_rag;
\c gherkin_rag
CREATE EXTENSION IF NOT EXISTS vector;
```

Create the schema (no data ingested yet):

```bash
python ff_ingest.py --schema-only
```

---

### Step 3 — Scrape your `.feature` files

Point the scraper at your features directory:

```bash
python ff_scraper.py --input ./features --output ./chunks.json --steps-output ./step_index.json
```

Output:
```
Parsing: features\manufacturing\product_factory_link.feature
  → 5 scenarios, 5 chunks
Parsing: features\manufacturing\work_order_assignment.feature
  → 5 scenarios, 5 chunks

Chunks written to chunks.json (10 total)
Step index written to step_index.json (28 unique steps)
```

**Optional flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | required | Directory to scan recursively for `.feature` files |
| `--output` | `chunks.json` | Output path for scenario chunks |
| `--steps-output` | `step_index.json` | Output path for step-level index |
| `--module` | *(auto-inferred)* | Override domain module tag for all files |

---

### Step 4 — Ingest into pgvector

```bash
python ff_ingest.py --chunks ./chunks.json --steps ./step_index.json
```

This will:
1. Batch-embed all chunks using `text-embedding-3-small`
2. Upsert into `ff_chunks` (scenario-level) and `ff_steps` (step-level)
3. Build IVFFlat cosine similarity indexes

Re-running is **idempotent** — existing rows are updated, not duplicated.

---

### Step 5 — Run the ASP.NET Core API

1. Copy `appsettings.example.json` → `appsettings.json` and fill in your values.
2. Add the NuGet packages to your project:

```bash
dotnet add package Npgsql
dotnet add package Pgvector
dotnet add package OpenAI
dotnet add package Microsoft.AspNetCore.OpenApi
```

3. Register CORS and the controller in `Program.cs`:

```csharp
builder.Services.AddCors(opts =>
    opts.AddDefaultPolicy(p =>
        p.WithOrigins(builder.Configuration.GetSection("Cors:AllowedOrigins").Get<string[]>()!)
         .AllowAnyHeader().AllowAnyMethod()));

builder.Services.AddControllers();

var app = builder.Build();
app.UseCors();
app.MapControllers();
app.Run();
```

4. Start the API:

```bash
dotnet run
# Listening on http://localhost:5000
```

---

### Step 6 — Open the UI

Open `index.html` directly in your browser (no build step needed):

```bash
# Windows — open in default browser:
start index.html

# Or serve locally with VS Code Live Server / Python:
python -m http.server 5500
# then navigate to http://localhost:5500
```

> **API endpoint field** in the UI defaults to `http://localhost:5000/api/gherkin/generate`.
> Update it if your API runs elsewhere.

---

## API Reference

### `POST /api/gherkin/generate`

**Request body:**

```json
{
  "prompt":        "Create a modeling object linking a product to a factory",
  "featureName":   "Product Factory Link",
  "featureNumber": "FF-042",
  "module":        "manufacturing",
  "tags":          ["@smoke"],
  "scenarioCount": 3
}
```

**Response:**

```json
{
  "featureFileContent": "# FF-042\nFeature: Product Factory Link\n\n  @smoke\n  Scenario: ...",
  "sourceScenarios": [
    "Successfully link a product to a factory",
    "Reject duplicate product-factory link"
  ],
  "warning": null
}
```

### `GET /api/gherkin/modules`

Returns all distinct domain modules in the vector store.

```json
{ "modules": ["manufacturing", "inventory", "shipping"] }
```

---

## Database Schema

### `ff_chunks` — scenario-level RAG collection

| Column | Type | Description |
|--------|------|-------------|
| `id` | TEXT PK | MD5 hash of scenario text |
| `text` | TEXT | Full scenario text (embedded) |
| `embedding` | vector(1536) | OpenAI embedding |
| `feature_name` | TEXT | Feature: header value |
| `scenario_title` | TEXT | Scenario name |
| `scenario_type` | TEXT | `Scenario` or `Scenario Outline` |
| `tags` | TEXT[] | All tags (feature + scenario level) |
| `entities` | TEXT[] | Extracted domain nouns |
| `module` | TEXT | Domain module (inferred from path) |
| `complexity` | TEXT | `simple` / `moderate` / `complex` |
| `raw_steps` | JSONB | `[{keyword, text}]` |
| `background_steps` | JSONB | Background steps included in context |

### `ff_steps` — step-level index

| Column | Type | Description |
|--------|------|-------------|
| `id` | TEXT PK | MD5 hash of step text |
| `text` | TEXT | `Given/When/Then <step text>` |
| `embedding` | vector(1536) | OpenAI embedding |
| `keyword` | TEXT | `given` / `when` / `then` / `and` |
| `step_text` | TEXT | Raw step text |
| `source_feature` | TEXT | Source `.feature` filename |

---

## Retrieval Strategy

The API uses **two-stage hybrid retrieval**:

1. **Metadata pre-filter** (exact match on `entities`, `module`, `tags` arrays)
2. **Cosine similarity ranking** via `embedding <=> query_vector` (pgvector)
3. Top-K results (default `k=8`) above a similarity threshold (default `0.30`) are passed as few-shot context to the LLM

This ensures the LLM only sees **relevant, domain-matched** reference scenarios, dramatically reducing hallucination of step phrasings.

---

## Customisation

### Domain entities (`ff_scraper.py`)

Edit the `domain_nouns` list in `extract_entities()` to match your project's vocabulary:

```python
domain_nouns = [
    "product", "factory", "order", "batch", "machine", ...
]
```

### Module inference (`ff_scraper.py`)

Edit `infer_module()` to match your directory structure:

```python
def infer_module(filename, feature_name):
    parts = Path(filename).parts
    return parts[-2] if len(parts) >= 2 else "general"
```

### LLM system prompt (`GherkinRagController.cs`)

Edit `BuildSystemPrompt()` to enforce your team's specific conventions (tag naming, step prefixes, table formats, etc.).

### Embedding model

To upgrade to `text-embedding-3-large` (3072 dims):
1. Update `EMBEDDING_MODEL=text-embedding-3-large` in `.env`
2. Change `VECTOR_DIM = 3072` in `ff_ingest.py`
3. Re-create the schema and re-ingest

---

## File Structure

```
rag-fector/
├── ff_scraper.py                   # Part 1 — .feature → JSON chunks
├── ff_ingest.py                    # Part 2 — JSON chunks → pgvector
├── GherkinRagController.cs         # ASP.NET Core RAG API controller
├── index.html                      # Part 3 — browser UI
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── appsettings.example.json        # .NET API config template
└── features/
    └── manufacturing/
        ├── product_factory_link.feature
        └── work_order_assignment.feature
```

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+Enter` | Generate Gherkin |
| `Space` / `Enter` in tag field | Add tag |
| `Backspace` (empty tag field) | Remove last tag |
