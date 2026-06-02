#!/usr/bin/env python3
"""
Download results for an already-created batch, given just its id.

  python get_results.py <batch_id> [-o out.jsonl] [--flavor auto|openai|anthropic]

The retrieval path differs by provider, so this dispatches on flavor:
  - OpenAI:    retrieve batch -> read output_file_id -> download file content
  - Anthropic: retrieve batch -> stream messages.batches.results(batch_id)

Flavor is auto-detected from the batch id prefix (msgbatch_ -> anthropic,
batch_ -> openai) unless --flavor is given. Auth/base-url come from the same
.env used by run_batch.py / run_batch_anthropic.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

import run_batch as openai_flow
import run_batch_anthropic as anthropic_flow

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = {
    "openai": ROOT / "batch_output.jsonl",
    "anthropic": ROOT / "batch_output_anthropic.jsonl",
}


def detect_flavor(batch_id: str) -> str:
    if batch_id.startswith("msgbatch"):
        return "anthropic"
    if batch_id.startswith("batch"):
        return "openai"
    raise SystemExit(
        f"Could not auto-detect flavor from batch id {batch_id!r}. "
        "Pass --flavor openai or --flavor anthropic."
    )


def get_openai_results(batch_id: str, output: Path) -> None:
    client = openai_flow.load_client()
    print(f"Retrieving OpenAI batch {batch_id} ...")
    batch = client.batches.retrieve(batch_id)
    print(f"  status={batch.status}")

    error_file_id = getattr(batch, "error_file_id", None)
    if batch.status in ("failed", "cancelled", "expired"):
        if error_file_id:
            openai_flow.download_file(
                client, error_file_id, output.with_suffix(".errors.jsonl")
            )
        raise SystemExit(f"Batch ended with status={batch.status}")

    output_file_id = getattr(batch, "output_file_id", None)
    if not output_file_id:
        raise SystemExit(
            f"Batch status={batch.status}; no output_file_id yet. "
            "It may still be processing."
        )

    openai_flow.download_file(client, output_file_id, output)
    openai_flow.summarize_output(output)


def get_anthropic_results(batch_id: str, output: Path) -> None:
    client = anthropic_flow.load_client()
    print(f"Retrieving Anthropic batch {batch_id} ...")
    batch = client.messages.batches.retrieve(batch_id)
    print(f"  processing_status={batch.processing_status}")

    if not getattr(batch, "results_url", None):
        raise SystemExit(
            f"Batch processing_status={batch.processing_status}; no results_url yet. "
            "It may still be processing."
        )

    anthropic_flow.download_results(client, batch_id, output)
    anthropic_flow.summarize_output(output)


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Download results for an existing batch by id"
    )
    parser.add_argument("batch_id", help="Existing batch id (batch_... or msgbatch_...)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Where to save the result JSONL (default depends on flavor)",
    )
    parser.add_argument(
        "--flavor",
        choices=("auto", "openai", "anthropic"),
        default="auto",
        help="Provider flavor (default: auto-detect from batch id)",
    )
    args = parser.parse_args()

    flavor = detect_flavor(args.batch_id) if args.flavor == "auto" else args.flavor
    output = args.output or DEFAULT_OUTPUT[flavor]
    print(f"Flavor: {flavor}")

    if flavor == "openai":
        get_openai_results(args.batch_id, output)
    else:
        get_anthropic_results(args.batch_id, output)

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
