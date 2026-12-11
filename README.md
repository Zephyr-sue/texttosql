# Natural-Language Database Assistant (Text-to-SQL Agent)

A clean, readable Text-to-SQL agent built with Python 3.11+, LangChain, `sqlglot`, FAISS, and Streamlit. You type a plain-English question about a SQLite database, and the agent selects relevant tables, generates a SQLite `SELECT` query, validates it for safety, runs it on a strictly read-only connection, retries up to 3 times if anything fails, and summarizes the result.

## Privacy Notice (Free-Tier APIs)

> **Important:** Free hosted LLM tiers (such as Google AI Studio and Groq) may use your prompts and responses to improve their products. **Use only sample or non-private databases** like Chinook when running with free hosted providers. For private data, switch to a local **Ollama** model.

## Project Structure

```text
text2sql/
  app.py              # Streamlit UI
  agent.py            # Explicit decide -> validate -> execute -> retry loop
  llm.py              # Provider-agnostic get_llm() factory (gemini, groq, ollama)
  db.py               # Read-only SQLite layer, get_schema(), run_query()
  schema_index.py     # FAISS + sentence-transformers table retrieval
  safety.py           # sqlglot AST validator (single SELECT only)
  prompts.py          # Centralized prompt templates
  table_descriptions.yaml
  eval/
    questions.yaml    # 20 Chinook test questions (5 easy, 10 medium, 5 hard)
    run_eval.py       # Evaluation harness comparing result sets
  tests/
    test_db.py
    test_safety.py
    test_agent.py
  scripts/
    download_sample_db.py
```

## Setup

1. **Create a virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Download the sample Chinook database:**

   ```bash
   python scripts/download_sample_db.py
   ```

   This downloads `Chinook_Sqlite.sqlite` to `data/chinook.db`.

3. **Configure environment variables:**

   Copy `.env.example` to `.env` and fill in your API key and model name:

   ```bash
   cp .env.example .env
   ```

   Model names and free-tier rate limits change frequently, so check each provider's current model list before setting `GEMINI_MODEL`, `GROQ_MODEL`, or `OLLAMA_MODEL` in `.env`:
   - **Gemini (AI Studio):** https://ai.google.dev/gemini-api/docs/models and https://ai.google.dev/gemini-api/docs/rate-limits
   - **Groq:** https://console.groq.com/docs/models and https://console.groq.com/docs/rate-limits
   - **Ollama (local):** https://ollama.com/library (e.g. `ollama pull qwen2.5-coder:7b`)

4. **Run the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

## Switching Providers

Change `LLM_PROVIDER` in `.env` (or use the dropdown in the Streamlit sidebar):
- `LLM_PROVIDER=gemini` (default, Google AI Studio free tier)
- `LLM_PROVIDER=groq` (fast free tier, lower daily limits)
- `LLM_PROVIDER=ollama` (fully local, no API key, no rate limits)

## Running Tests

All unit tests run without any API key (the LLM is mocked):

```bash
pytest -v
```

## Running the Evaluation Harness

Compare accuracy, average attempts, and latency across providers and with table retrieval on vs. off:

```bash
python eval/run_eval.py --provider gemini --retrieval on
python eval/run_eval.py --provider gemini --retrieval off
python eval/run_eval.py --provider ollama --retrieval on
```

Results are saved to `eval/results/<provider>_<timestamp>.json`.

### Evaluation Results

| Provider | Model | Table Retrieval | Easy (5) | Medium (10) | Hard (5) | Overall (20) | Avg Attempts | Avg Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini | `gemini-3.5-flash-lite` | on (Hybrid RAG) | 100.0% | 90.0% | 80.0% | 90.0% (18/20) | 1.00 | 7.51s |
| gemini | `gemini-3.5-flash-lite` | off | 100.0% | 90.0% | 80.0% | 90.0% (18/20) | 1.05 | 6.89s |
| ollama | `qwen2.5-coder:7b` | on | - | - | - | - | - | - |

### Hybrid RAG & Large-Schema Testing

`schema_index.py` uses **Hybrid RAG + 1-hop Foreign-Key (FK) graph expansion**:
- **Dense / Semantic:** FAISS + `sentence-transformers` (with a pure-Python TF-IDF cosine fallback if native DLLs are blocked).
- **Sparse / Lexical:** Pure-Python Okapi **BM25** for exact table and column name matching.
- **Fusion:** **Reciprocal Rank Fusion (RRF)** merges both rankings, then 1-hop FK expansion adds directly linked tables so `JOIN` queries have full context.

To test retrieval on a larger schema than Chinook (11 tables), generate the 24-table `enterprise_erp.db` and run the test suite (29 tests) and evaluation:

```bash
python scripts/create_large_sample_db.py
pytest -v
python eval/run_eval.py --provider gemini --retrieval on --questions eval/erp_questions.yaml
```

#### Enterprise ERP (24 tables, 10 questions) Results

| Provider | Model | Table Retrieval | Easy (3) | Medium (4) | Hard (3) | Overall (10) | Avg Attempts | Avg Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini | `gemini-3.5-flash-lite` | on (Hybrid RAG) | 100.0% | 50.0% | 66.7% | 70.0% (7/10) | 1.00 | 7.95s |
| gemini | `gemini-3.5-flash-lite` | off | 100.0% | 50.0% | 66.7% | 70.0% (7/10) | 1.10 | 4.15s |

## What Went Wrong and What I Changed

- **CTEs flagged as unknown tables:** `sqlglot`'s `find_all(exp.Table)` returns CTE names (e.g., `WITH CustomerTotals AS (...)`). Fixed in `safety.py` by collecting `exp.CTE` aliases and excluding them from the schema table check.
- **Messy markdown fences from smaller models:** Local 7B models often wrap SQL in ` ```sql ` blocks or prepend `"Here is the query:"`. Added `strip_markdown_fences()` in `agent.py` to extract the SQL cleanly before parsing.
- **Read-only defense in depth:** Opening SQLite with `?mode=ro` plus `PRAGMA query_only = ON` ensures writes fail at the database engine level even if a query ever slipped past `safety.py`.
