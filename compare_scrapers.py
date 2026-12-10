#!/usr/bin/env python3
"""Run the same news query through Tavily, Serper, and Firecrawl."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from tavily import TavilyClient


def slugify(value: str, limit: int = 70) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return (slug[:limit].strip("-") or "query")


def clean_text(value: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def tavily_search(query: str, limit: int, api_key: str) -> dict[str, Any]:
    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, topic="news", max_results=limit)
    results = response.get("results", [])
    urls = list(dict.fromkeys(
        str(item.get("url", "")).strip()
        for item in results
        if str(item.get("url", "")).strip()
    ))

    extracted: dict[str, str] = {}
    if urls:
        extraction = client.extract(urls=urls[:20], extract_depth="basic", format="text")
        extracted = {
            str(item.get("url", "")).strip(): str(item.get("raw_content") or "")
            for item in extraction.get("results", [])
        }

    for item in results:
        item["raw_content"] = extracted.get(str(item.get("url", "")).strip(), "")
    return {"search": response, "results": results}


def serper_search(query: str, limit: int, api_key: str) -> dict[str, Any]:
    response = requests.post(
        "https://google.serper.dev/news",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": limit},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def firecrawl_search(query: str, limit: int, api_key: str) -> dict[str, Any]:
    response = requests.post(
        "https://api.firecrawl.dev/v2/search",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "query": query,
            "limit": limit,
            "sources": [{"type": "news"}],
            "scrapeOptions": {"formats": [{"type": "markdown"}]},
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("success", True):
        raise RuntimeError(data.get("error", "Firecrawl search failed"))
    return data


def records_for(provider: str, response: dict[str, Any]) -> list[dict[str, Any]]:
    if provider == "tavily":
        return response.get("results", [])
    if provider == "serper":
        return response.get("news", [])
    return response.get("data", {}).get("news", [])


def article_fields(provider: str, item: dict[str, Any]) -> tuple[str, str, str, str, str]:
    if provider == "tavily":
        return (
            str(item.get("title") or "Untitled"),
            str(item.get("url") or ""),
            str(item.get("published_date") or "Unknown"),
            str(item.get("content") or ""),
            str(item.get("raw_content") or ""),
        )
    if provider == "serper":
        return (
            str(item.get("title") or "Untitled"),
            str(item.get("link") or ""),
            str(item.get("date") or "Unknown"),
            str(item.get("snippet") or ""),
            "",
        )
    metadata = item.get("metadata") or {}
    return (
        str(item.get("title") or metadata.get("title") or "Untitled"),
        str(item.get("url") or metadata.get("url") or ""),
        str(item.get("date") or "Unknown"),
        str(item.get("snippet") or item.get("description") or metadata.get("description") or ""),
        str(item.get("markdown") or ""),
    )


def save_provider_output(
    provider: str,
    query: str,
    response: dict[str, Any],
    run_id: str,
) -> int:
    folder = Path("articles") / provider
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = folder / f"{run_id}_response.json"
    raw_path.write_text(
        json.dumps({"query": query, "response": response}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    records = records_for(provider, response)
    for index, item in enumerate(records, start=1):
        title, url, published, snippet, content = article_fields(provider, item)
        identity = url or f"{title}-{index}"
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
        filename = f"{run_id}_{index:02}_{slugify(title)}_{suffix}.txt"
        source_text = clean_text(content) or clean_text(snippet)
        content_kind = "Extracted article text" if content.strip() else "Search result snippet"
        document = (
            f"Provider: {provider}\n"
            f"Position: {index}\n"
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Published: {published}\n"
            f"Search query: {query}\n"
            f"Content type: {content_kind}\n\n"
            f"{source_text}\n"
        )
        (folder / filename).write_text(document, encoding="utf-8")

    print(f"{provider}: saved {len(records)} result(s) in .\\articles\\{provider}\\")
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search Tavily, Serper, and Firecrawl with one query and save separate outputs."
    )
    parser.add_argument("--query", help="Search query; if omitted, enter it at the prompt.")
    parser.add_argument(
        "--max-results", type=int, default=10,
        help="Results requested from each provider (1-20; default: 10).",
    )
    args = parser.parse_args()

    if not 1 <= args.max_results <= 20:
        parser.error("--max-results must be between 1 and 20.")
    query = (args.query or input("News search query: ")).strip()
    if not query:
        parser.error("The search query cannot be empty.")

    load_dotenv()
    keys = {
        "tavily": os.getenv("TAVILY_API_KEY", "").strip(),
        "serper": os.getenv("SERPER_API_KEY", "").strip(),
        "firecrawl": os.getenv("FIRECRAWL_API_KEY", "").strip(),
    }
    missing = [name for name, key in keys.items() if not key]
    if missing:
        print(
            "Add these API keys to .env before running: " + ", ".join(missing),
            file=sys.stderr,
        )
        return 1

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slugify(query, 40)}"
    providers = {
        "tavily": lambda: tavily_search(query, args.max_results, keys["tavily"]),
        "serper": lambda: serper_search(query, args.max_results, keys["serper"]),
        "firecrawl": lambda: firecrawl_search(query, args.max_results, keys["firecrawl"]),
    }

    failures = 0
    for provider, search in providers.items():
        try:
            response = search()
            save_provider_output(provider, query, response, run_id)
        except Exception as exc:
            failures += 1
            print(f"{provider}: request failed: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
