#!/usr/bin/env python3
"""
Build batch_input_anthropic.jsonl for Anthropic Message Batches workflows.

Anthropic's Message Batches API takes a list of requests, each shaped as:
  {"custom_id": "...", "params": {"model", "max_tokens", "messages", ...}}
(see https://docs.claude.com/en/docs/build-with-claude/batch-processing)

Unlike the OpenAI flow there is no file upload step: run_batch_anthropic.py
reads this JSONL and passes the lines straight into batches.create(requests=...).

Default: uses bundled data/sample_prompts.json (works offline).
Optional: --download fetches a small public CSV of prompts (no API key needed).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPTS = ROOT / "data" / "sample_prompts.json"
DEFAULT_OUTPUT = ROOT / "batch_input_anthropic.jsonl"

# Small, stable public dataset (~150 rows). First column is the prompt text.
DOWNLOAD_URL = (
    "https://huggingface.co/datasets/fka/awesome-chatgpt-prompts/"
    "resolve/main/prompts.csv"
)


def load_local_prompts(path: Path) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(f"{path} must be a JSON array of strings")
    return [s.strip() for s in raw if s.strip()]


def download_prompts(limit: int) -> list[str]:
    print(f"Downloading prompts from {DOWNLOAD_URL} ...")
    req = urllib.request.Request(
        DOWNLOAD_URL,
        headers={"User-Agent": "batch-inference-test/1.0"},
    )
    ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            text = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        raise SystemExit(f"Download failed: {e}") from e

    reader = csv.DictReader(io.StringIO(text))
    if "act" not in (reader.fieldnames or []):
        raise SystemExit("Unexpected CSV format (expected an 'act' column).")

    prompts: list[str] = []
    for row in reader:
        body = (row.get("prompt") or "").strip()
        if not body:
            continue
        label = (row.get("act") or "prompt").strip()
        prompts.append(f"[{label}] {body}")
        if len(prompts) >= limit:
            break

    if not prompts:
        raise SystemExit("No prompts parsed from downloaded CSV.")
    return prompts


def to_batch_line(custom_id: str, model: str, user_content: str, max_tokens: int) -> dict:
    """Anthropic Message Batches request shape: {custom_id, params}."""
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": user_content}],
        },
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate batch_input_anthropic.jsonl (Anthropic Message Batches)"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSONL path (default: {DEFAULT_OUTPUT.name})",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="claude-sonnet-4-5",
        help="Model name written into each request's params",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=8,
        help="Max number of requests in the JSONL file",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="max_tokens for each request (Anthropic requires >= 1)",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=DEFAULT_PROMPTS,
        help="Local JSON file: array of prompt strings",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download prompts from a public Hugging Face CSV instead of local file",
    )
    args = parser.parse_args()

    if args.limit < 1:
        raise SystemExit("--limit must be >= 1")
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be >= 1 (max_tokens: 0 is rejected by batches)")

    if args.download:
        prompts = download_prompts(args.limit)
    else:
        if not args.prompts_file.is_file():
            raise SystemExit(f"Prompts file not found: {args.prompts_file}")
        prompts = load_local_prompts(args.prompts_file)[: args.limit]

    rows = [
        to_batch_line(f"req-{i:04d}", args.model, text, args.max_tokens)
        for i, text in enumerate(prompts, start=1)
    ]
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} requests -> {args.output}")
    print("Preview (first line):")
    print(json.dumps(rows[0], ensure_ascii=False)[:200] + "...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
