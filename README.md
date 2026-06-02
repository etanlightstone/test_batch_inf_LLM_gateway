# Batch inference test scripts

A small toolkit for testing **batch inference** against a custom endpoint, with two flavors:

- **OpenAI-compatible** Batch API (`/v1/files` + `/v1/batches`) — `run_batch.py`
- **Anthropic** Message Batches API (`/v1/messages/batches`) — `run_batch_anthropic.py`

Both authenticate by fetching a bearer token from the **Domino sidecar** (`http://localhost:8899/access-token`) on every request, so it works inside a Domino workspace without hard-coded keys. See [Auth](#auth-domino-bearer-token).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set the base URL(s) and model. Auth is automatic in Domino.
```

---

## OpenAI-compatible flow

### 1. Generate `batch_input.jsonl`

Each line is one request: `{custom_id, method, url, body}`.

```bash
python generate_batch_input.py                 # offline, bundled prompts
python generate_batch_input.py --download -n 10 # prompts from a public CSV
```

Options:

- `-m MODEL` — model name embedded in each JSONL line
- `-n N` — number of requests (default: 8)
- `-o path.jsonl` — output path
- `--prompts-file data/sample_prompts.json` — your own JSON array of strings

### 2. Run the batch

```bash
python run_batch.py
```

Uploads `batch_input.jsonl`, creates a batch, polls until finished, downloads `batch_output.jsonl`.

Useful flags:

- `--poll-interval 30` — slower polling
- `--timeout 7200` — wait up to 2 hours
- `--skip-upload --batch-id batch_xxx` — resume polling an existing job

Requires `OPENAI_BASE_URL` (and optional `BATCH_MODEL`).

---

## Anthropic Message Batches flow

The key difference from OpenAI: there is **no file upload** — requests are sent inline, status reaches `ended`, and results are **streamed** back. See [Anthropic batch processing](https://docs.claude.com/en/docs/build-with-claude/batch-processing).

```bash
# 1. Generate Anthropic-shaped input ({custom_id, params})
python generate_batch_input_anthropic.py -m claude-sonnet-4-5 -n 10

# 2. Run: create -> poll processing_status -> stream results
python run_batch_anthropic.py
```

Set `ANTHROPIC_BASE_URL` to your Domino gateway host (e.g. `https://<host>/apps/<app-id>/anthropic`); the SDK appends `/v1/messages/batches`. Per the Domino gateway docs, the client is built with `auth_token` so it sends `Authorization: Bearer …` (not `X-Api-Key`). Flags mirror `run_batch.py`, except resume uses `--skip-create --batch-id msgbatch_xxx`.

---

## Fetch results for an existing batch

`get_results.py` downloads results given only a batch id. It auto-detects the flavor from the id prefix (`msgbatch_` → Anthropic, `batch_` → OpenAI):

```bash
python get_results.py batch_abc123              # OpenAI
python get_results.py msgbatch_xyz789           # Anthropic
python get_results.py <id> --flavor anthropic -o out.jsonl
```

Retrieval differs by provider (OpenAI downloads the batch's `output_file_id`; Anthropic streams `messages.batches.results`), so the one script dispatches on flavor and reuses the same `.env` auth as the run scripts.

---

## Auth (Domino bearer token)

Both runners (and `get_results.py`) resolve the token dynamically on every request, in this order:

1. `API_KEY_OVERRIDE` — local dev override
2. `DOMINO_LLM_GATEWAY_TOKEN_URL` (default `http://localhost:8899/access-token`) — the Domino sidecar
3. `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — static fallback
4. `DOMINO_API_KEY` — published-app fallback

Re-fetching per request matters: Domino tokens expire quickly, so a long-running poll stays authenticated as the token rotates.

---

## Files

| File | Purpose |
|------|---------|
| `generate_batch_input.py` | Build OpenAI batch input JSONL |
| `run_batch.py` | Run OpenAI-compatible batch end-to-end |
| `batch_input.jsonl` / `batch_output.jsonl` | OpenAI input / results |
| `generate_batch_input_anthropic.py` | Build Anthropic batch input JSONL |
| `run_batch_anthropic.py` | Run Anthropic Message Batches end-to-end |
| `batch_input_anthropic.jsonl` / `batch_output_anthropic.jsonl` | Anthropic input / results |
| `get_results.py` | Download results for an existing batch id (both flavors) |
| `data/sample_prompts.json` | Built-in test prompts (works offline) |
| `.env` | `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL`, model, optional token URL |

---

## Notes

- Your endpoint must support **batch** APIs, not only single `POST` completions.
- If a batch call returns 404, the host may not implement that workflow yet.
- All lines in one input JSONL should use the same model; regenerate after changing it.
- Anthropic requires `max_tokens >= 1` per request (`max_tokens: 0` is rejected in batches).
