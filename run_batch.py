#!/usr/bin/env python3
"""
Run an OpenAI-compatible batch job end-to-end:

  upload JSONL -> create batch -> poll -> download output JSONL

Configure via .env (see .env.example) or environment variables:
  OPENAI_BASE_URL (required)
  OPENAI_API_KEY (optional static fallback)
  DOMINO_LLM_GATEWAY_TOKEN_URL (optional; default http://localhost:8899/access-token)
  API_KEY_OVERRIDE (optional local dev override)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "batch_input.jsonl"
DEFAULT_OUTPUT = ROOT / "batch_output.jsonl"
DEFAULT_DOMINO_TOKEN_URL = "http://localhost:8899/access-token"
PLACEHOLDER_API_KEYS = frozenset({"", "your-api-key-here"})

TERMINAL_STATUSES = {
    "completed",
    "failed",
    "cancelled",
    "expired",
    "succeeded",  # some compatible servers use this instead of "completed"
}


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"Missing {name}. Copy .env.example to .env and set it, or export in your shell."
        )
    return value


def fetch_domino_access_token() -> str:
    """Resolve the bearer token used as the OpenAI API key.

    Domino workspace sidecar tokens expire quickly, so this is invoked
    before each outbound API call via the OpenAI client's api_key provider.
    """
    override = os.environ.get("API_KEY_OVERRIDE", "").strip()
    if override:
        return override

    token_url = os.environ.get(
        "DOMINO_LLM_GATEWAY_TOKEN_URL", DEFAULT_DOMINO_TOKEN_URL
    ).strip()
    if token_url:
        try:
            req = urllib.request.Request(
                token_url,
                headers={"User-Agent": "batch-inference-test/1.0"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                token = resp.read().decode("utf-8").strip()
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            if token:
                return token
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            sidecar_error = exc
        else:
            sidecar_error = None
    else:
        sidecar_error = None

    static_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if static_key not in PLACEHOLDER_API_KEYS:
        return static_key

    domino_api_key = os.environ.get("DOMINO_API_KEY", "").strip()
    if domino_api_key:
        return domino_api_key

    if token_url and sidecar_error is not None:
        raise SystemExit(
            f"Could not fetch Domino access token from {token_url}: {sidecar_error}\n"
            "Set API_KEY_OVERRIDE or OPENAI_API_KEY, or run inside a Domino workspace."
        )
    raise SystemExit(
        "No API credentials available. Configure DOMINO_LLM_GATEWAY_TOKEN_URL, "
        "API_KEY_OVERRIDE, OPENAI_API_KEY, or DOMINO_API_KEY."
    )


def load_client() -> OpenAI:
    base_url = require_env("OPENAI_BASE_URL")
    return OpenAI(api_key=fetch_domino_access_token, base_url=base_url)


def upload_batch_file(client: OpenAI, path: Path) -> str:
    print(f"Uploading {path} ...")
    with path.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    print(f"  input file id: {uploaded.id}")
    return uploaded.id


def create_batch(client: OpenAI, input_file_id: str, endpoint: str) -> str:
    print("Creating batch ...")
    batch = client.batches.create(
        input_file_id=input_file_id,
        endpoint=endpoint,
        completion_window="24h",
    )
    print(f"  batch id: {batch.id}  status: {batch.status}")
    return batch.id


def poll_batch(
    client: OpenAI,
    batch_id: str,
    interval_sec: float,
    timeout_sec: float,
) -> object:
    deadline = time.time() + timeout_sec
    while True:
        batch = client.batches.retrieve(batch_id)
        counts = getattr(batch, "request_counts", None)
        extra = ""
        if counts is not None:
            extra = (
                f" completed={getattr(counts, 'completed', '?')}"
                f" failed={getattr(counts, 'failed', '?')}"
                f" total={getattr(counts, 'total', '?')}"
            )
        print(f"  status={batch.status}{extra}")

        if batch.status in TERMINAL_STATUSES:
            return batch

        if time.time() > deadline:
            raise SystemExit(
                f"Timed out after {timeout_sec}s. Batch still {batch.status}. "
                f"Check later: GET batches/{batch_id}"
            )

        time.sleep(interval_sec)


def download_file(client: OpenAI, file_id: str, dest: Path) -> None:
    print(f"Downloading {file_id} -> {dest}")
    content = client.files.content(file_id)
    dest.write_bytes(content.read())


def summarize_output(path: Path, max_lines: int = 5) -> None:
    if not path.is_file():
        return
    print(f"\nOutput preview ({path}):")
    shown = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row.get("custom_id", "?")
            err = row.get("error")
            if err:
                print(f"  {cid}: ERROR {err}")
            else:
                body = row.get("response", {}).get("body", {})
                choices = body.get("choices") or []
                text = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    text = (msg.get("content") or "")[:120]
                print(f"  {cid}: {text!r}")
            shown += 1
            if shown >= max_lines:
                break


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Run OpenAI-compatible batch inference")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input JSONL (from generate_batch_input.py)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to save the result JSONL",
    )
    parser.add_argument(
        "--endpoint",
        default="/v1/chat/completions",
        help="Batch endpoint (must match lines in input JSONL)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=15.0,
        help="Seconds between status checks",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="Max seconds to wait for batch completion",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Only poll/download using --batch-id (reuse existing job)",
    )
    parser.add_argument(
        "--batch-id",
        default="",
        help="Existing batch id (with --skip-upload)",
    )
    parser.add_argument(
        "--input-file-id",
        default="",
        help="Existing uploaded file id (skip upload, only create batch)",
    )
    args = parser.parse_args()

    client = load_client()

    if args.skip_upload:
        if not args.batch_id:
            raise SystemExit("--skip-upload requires --batch-id")
        batch_id = args.batch_id
    else:
        if not args.input.is_file():
            raise SystemExit(
                f"Input not found: {args.input}\n"
                "Run: python generate_batch_input.py"
            )
        input_file_id = (
            args.input_file_id
            if args.input_file_id
            else upload_batch_file(client, args.input)
        )
        batch_id = create_batch(client, input_file_id, args.endpoint)

    batch = poll_batch(client, batch_id, args.poll_interval, args.timeout)

    output_file_id = getattr(batch, "output_file_id", None)
    error_file_id = getattr(batch, "error_file_id", None)

    if batch.status in ("failed", "cancelled", "expired"):
        if error_file_id:
            download_file(client, error_file_id, args.output.with_suffix(".errors.jsonl"))
        raise SystemExit(f"Batch ended with status={batch.status}")

    if not output_file_id:
        raise SystemExit(
            f"Batch status={batch.status} but no output_file_id on response. "
            "Your server may use a different field name."
        )

    download_file(client, output_file_id, args.output)
    summarize_output(args.output)
    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
