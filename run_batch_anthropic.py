#!/usr/bin/env python3
"""
Run an Anthropic Message Batches job end-to-end:

  read JSONL -> create batch -> poll processing_status -> stream results JSONL

Unlike the OpenAI flow there is no file upload step. Each line of the input
JSONL is an Anthropic batch request ({"custom_id", "params"}); the lines are
passed straight into messages.batches.create(requests=[...]).
See https://docs.claude.com/en/docs/build-with-claude/batch-processing

Configure via .env (see .env.example) or environment variables:
  ANTHROPIC_BASE_URL (required; your custom/gateway endpoint host)
  ANTHROPIC_API_KEY (optional static fallback)
  DOMINO_LLM_GATEWAY_TOKEN_URL (optional; default http://localhost:8899/access-token)
  API_KEY_OVERRIDE (optional local dev override)

Auth: the bearer token is fetched from the Domino sidecar on every API call
(tokens expire quickly), sent as `Authorization: Bearer <token>`.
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
from anthropic import Anthropic

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "batch_input_anthropic.jsonl"
DEFAULT_OUTPUT = ROOT / "batch_output_anthropic.jsonl"
DEFAULT_DOMINO_TOKEN_URL = "http://localhost:8899/access-token"
PLACEHOLDER_API_KEYS = frozenset({"", "your-api-key-here"})


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"Missing {name}. Copy .env.example to .env and set it, or export in your shell."
        )
    return value


def fetch_domino_access_token() -> str:
    """Resolve the bearer token used to authenticate with the endpoint.

    Domino workspace sidecar tokens expire quickly, so this is invoked
    before each outbound API call (see DominoAnthropic.auth_headers).
    """
    override = os.environ.get("API_KEY_OVERRIDE", "").strip()
    if override:
        return override

    token_url = os.environ.get(
        "DOMINO_LLM_GATEWAY_TOKEN_URL", DEFAULT_DOMINO_TOKEN_URL
    ).strip()
    sidecar_error: Exception | None = None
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

    static_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if static_key not in PLACEHOLDER_API_KEYS:
        return static_key

    domino_api_key = os.environ.get("DOMINO_API_KEY", "").strip()
    if domino_api_key:
        return domino_api_key

    if token_url and sidecar_error is not None:
        raise SystemExit(
            f"Could not fetch Domino access token from {token_url}: {sidecar_error}\n"
            "Set API_KEY_OVERRIDE or ANTHROPIC_API_KEY, or run inside a Domino workspace."
        )
    raise SystemExit(
        "No API credentials available. Configure DOMINO_LLM_GATEWAY_TOKEN_URL, "
        "API_KEY_OVERRIDE, ANTHROPIC_API_KEY, or DOMINO_API_KEY."
    )


class DominoAnthropic(Anthropic):
    """Anthropic client that injects a freshly fetched Domino bearer token.

    Per the Domino gateway docs, the client is constructed with ``auth_token``
    (not ``api_key``) so the SDK sends ``Authorization: Bearer ...`` instead of
    ``X-Api-Key``. The SDK reads ``auth_headers`` while building each request,
    so overriding it re-acquires the token per call and survives quick token
    rotation during long-running batch polls.
    """

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {fetch_domino_access_token()}"}


def load_client() -> Anthropic:
    base_url = require_env("ANTHROPIC_BASE_URL")
    # auth_token => Authorization: Bearer ...; the placeholder is replaced
    # per-request by the dynamic auth_headers override above.
    return DominoAnthropic(
        auth_token="placeholder-overridden-by-auth-headers", base_url=base_url
    )


def load_requests(path: Path) -> list[dict]:
    requests: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if "custom_id" not in row or "params" not in row:
                raise SystemExit(
                    f"{path}:{lineno}: each line needs 'custom_id' and 'params' "
                    "(run generate_batch_input_anthropic.py)"
                )
            requests.append(row)
    if not requests:
        raise SystemExit(f"No requests found in {path}")
    return requests


def create_batch(client: Anthropic, requests: list[dict]) -> str:
    print(f"Creating batch with {len(requests)} requests ...")
    batch = client.messages.batches.create(requests=requests)
    print(f"  batch id: {batch.id}  status: {batch.processing_status}")
    return batch.id


def poll_batch(
    client: Anthropic,
    batch_id: str,
    interval_sec: float,
    timeout_sec: float,
) -> object:
    deadline = time.time() + timeout_sec
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        counts = getattr(batch, "request_counts", None)
        extra = ""
        if counts is not None:
            extra = (
                f" processing={getattr(counts, 'processing', '?')}"
                f" succeeded={getattr(counts, 'succeeded', '?')}"
                f" errored={getattr(counts, 'errored', '?')}"
                f" canceled={getattr(counts, 'canceled', '?')}"
                f" expired={getattr(counts, 'expired', '?')}"
            )
        print(f"  processing_status={batch.processing_status}{extra}")

        if batch.processing_status == "ended":
            return batch

        if time.time() > deadline:
            raise SystemExit(
                f"Timed out after {timeout_sec}s. Batch still "
                f"{batch.processing_status}. Resume later: "
                f"--skip-create --batch-id {batch_id}"
            )

        time.sleep(interval_sec)


def _result_to_dict(result: object) -> dict:
    for attr in ("model_dump", "to_dict", "dict"):
        fn = getattr(result, attr, None)
        if callable(fn):
            try:
                return fn(mode="json") if attr == "model_dump" else fn()
            except TypeError:
                return fn()
    raise TypeError(f"Cannot serialize result of type {type(result)!r}")


def download_results(client: Anthropic, batch_id: str, dest: Path) -> int:
    print(f"Streaming results for {batch_id} -> {dest}")
    count = 0
    with dest.open("w", encoding="utf-8") as f:
        for result in client.messages.batches.results(batch_id):
            f.write(json.dumps(_result_to_dict(result), ensure_ascii=False) + "\n")
            count += 1
    print(f"  wrote {count} result lines")
    return count


def _extract_text(message: dict) -> str:
    blocks = message.get("content") or []
    parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    return "".join(parts)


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
            result = row.get("result", {})
            rtype = result.get("type", "?")
            if rtype == "succeeded":
                text = _extract_text(result.get("message", {}))[:120]
                print(f"  {cid}: {text!r}")
            elif rtype == "errored":
                print(f"  {cid}: ERROR {result.get('error')}")
            else:
                print(f"  {cid}: {rtype}")
            shown += 1
            if shown >= max_lines:
                break


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Run Anthropic Message Batches inference")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input JSONL (from generate_batch_input_anthropic.py)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to save the result JSONL",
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
        "--skip-create",
        action="store_true",
        help="Only poll/download using --batch-id (reuse existing job)",
    )
    parser.add_argument(
        "--batch-id",
        default="",
        help="Existing batch id (with --skip-create)",
    )
    args = parser.parse_args()

    client = load_client()

    if args.skip_create:
        if not args.batch_id:
            raise SystemExit("--skip-create requires --batch-id")
        batch_id = args.batch_id
    else:
        if not args.input.is_file():
            raise SystemExit(
                f"Input not found: {args.input}\n"
                "Run: python generate_batch_input_anthropic.py"
            )
        requests = load_requests(args.input)
        batch_id = create_batch(client, requests)

    batch = poll_batch(client, batch_id, args.poll_interval, args.timeout)

    if not getattr(batch, "results_url", None):
        raise SystemExit(
            f"Batch {batch_id} ended (status={batch.processing_status}) but has no "
            "results_url. Nothing to download."
        )

    download_results(client, batch_id, args.output)
    summarize_output(args.output)
    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
