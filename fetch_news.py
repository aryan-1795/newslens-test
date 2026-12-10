#!/usr/bin/env python3
"""Search Tavily for news and save extracted article text as separate files."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

GROQ_MODEL = "openai/gpt-oss-120b"


def clean_text(text: str) -> str:
    """Trim excess whitespace while retaining paragraph breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def article_filename(title: str, url: str) -> str:
    """Build a filesystem-safe filename with a stable URL-based suffix."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
    slug = slug[:80].strip("-") or "news-article"
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{url_hash}.txt"


def verify_article(groq_client, query: str, article: dict) -> str:
    """Return TRUE only for relevant news with independently corroborated claims."""
    prompt = f"""You are checking whether a candidate web page should be kept as a news article.

User's search query or claim: {query}
Candidate result title: {article.get('title', '')}
Candidate result URL: {article.get('url', '')}
Published date: {article.get('published_date', 'Unknown')}

Before deciding, you MUST use the browser_search tool to search for the claim in
the user's query and inspect the candidate result. Do not answer from memory or
assume a title or URL alone proves a claim.
Reply exactly TRUE only if BOTH conditions hold:
1. This is an actual news report materially relevant to the search topic, not a profile,
   directory, social account, generic biography, or unrelated page.
2. Reliable independent sources support the central factual claim.

Reply exactly NOT TRUE if either condition fails, the claim is contradicted, or evidence
is insufficient. Do not explain your answer. Output only TRUE or NOT TRUE."""

    request = {
        "model": GROQ_MODEL,
        "tools": [{"type": "browser_search"}],
        "tool_choice": "required",
        "reasoning_effort": "low",
        "max_completion_tokens": 2048,
    }
    try:
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            **request,
        )
    except Exception as exc:
        # A required tool call can occasionally be skipped by the model. Retry
        # once with a short, explicit search instruction instead of labeling it.
        if "Tool choice is required" not in str(exc) or "did not call a tool" not in str(exc):
            raise
        retry_prompt = (
            f"Use browser_search to search this claim before judging it: {query}. "
            f"Check this result: {article.get('title', '')} {article.get('url', '')}. "
            "Return exactly TRUE only if it is a relevant news report and reliable "
            "independent sources confirm the claim. Otherwise return exactly NOT TRUE. "
            "Do not provide any other text."
        )
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": retry_prompt}],
            **request,
        )
    answer = response.choices[0].message.content or ""
    first_line = answer.strip().splitlines()[0] if answer.strip() else ""
    match = re.match(r"\s*(NOT\s+TRUE|TRUE)\b", first_line.upper())
    return re.sub(r"\s+", " ", match.group(1)) if match else "NOT TRUE"


def verify_existing_articles(groq_client, output_dir: Path, fallback_query: str | None) -> int:
    """Classify existing top-level article files and quarantine rejected pages."""
    files = sorted(output_dir.glob("*.txt")) if output_dir.exists() else []
    if not files:
        print(f"No existing .txt articles found in {output_dir}.")
        return 0

    rejected_dir = output_dir / "rejected"
    rejected_count = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        header = text.partition("\n\n")[0]
        metadata = {}
        for line in header.splitlines():
            key, colon, value = line.partition(":")
            if colon:
                metadata[key.strip().casefold()] = value.strip()

        query = metadata.get("search query") or fallback_query or ""
        if not query:
            print(
                f"Cannot verify {path.name}: no Search query metadata; pass --query.",
                file=sys.stderr,
            )
            return 1

        article = {
            "title": metadata.get("title", path.stem),
            "url": metadata.get("url", ""),
            "published_date": metadata.get("published", "Unknown"),
        }
        verdict = verify_article(groq_client, query, article)
        print(f"{verdict} — {path.name}")
        if verdict == "NOT TRUE":
            rejected_dir.mkdir(parents=True, exist_ok=True)
            destination = rejected_dir / path.name
            suffix = 2
            while destination.exists():
                destination = rejected_dir / f"{path.stem}-{suffix}.txt"
                suffix += 1
            shutil.move(str(path), str(destination))
            rejected_count += 1

    print(
        f"Verified {len(files) - rejected_count} article(s); moved {rejected_count} rejected or unverified page(s) to {rejected_dir}."
    )
    return 0


def save_articles(results: list[dict], query: str, output_dir: Path) -> tuple[int, int]:
    """Save each unique result that has extracted article text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = 0
    seen_urls: set[str] = set()

    for result in results:
        url = str(result.get("url", "")).strip()
        title = str(result.get("title", "Untitled article")).strip() or "Untitled article"
        content = clean_text(str(result.get("raw_content") or ""))

        if not url or url in seen_urls or not content:
            skipped += 1
            continue
        seen_urls.add(url)

        published = str(result.get("published_date") or "Unknown")
        document = (
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Published: {published}\n"
            f"Search query: {query}\n\n"
            f"{content}\n"
        )
        path = output_dir / article_filename(title, url)
        # Never overwrite an existing article, including one from an earlier run.
        suffix = 2
        while path.exists():
            stem = path.stem.rsplit("-", 1)[0]
            path = output_dir / f"{stem}-{suffix}.txt"
            suffix += 1
        path.write_text(document, encoding="utf-8")
        print(f"Saved: {path}")
        saved += 1

    return saved, skipped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search Tavily news and save extracted article text as .txt files."
    )
    parser.add_argument(
        "--query",
        help="Search topic. If omitted, the program asks for it interactively.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Number of results to request (1-20; default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("articles") / "tavily",
        help="Directory for article text files (default: ./articles/tavily).",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify existing top-level .txt files and move NOT TRUE files into articles/tavily/rejected/.",
    )
    args = parser.parse_args()

    if not 1 <= args.max_results <= 20:
        parser.error("--max-results must be between 1 and 20.")

    load_dotenv()
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        print(
            "Error: GROQ_API_KEY is empty. Add your Groq key to the .env file.",
            file=sys.stderr,
        )
        return 1

    if not args.verify_existing and not tavily_key:
        print(
            "Error: TAVILY_API_KEY is empty. Add your Tavily key to the .env file.",
            file=sys.stderr,
        )
        return 1

    query = (args.query or "").strip()
    if not args.verify_existing and not query:
        query = input("News search query: ").strip()
    if not args.verify_existing and not query:
        parser.error("The search query cannot be empty.")

    try:
        groq_client = Groq(api_key=groq_key)
        if args.verify_existing:
            return verify_existing_articles(groq_client, args.output_dir, query or None)

        client = TavilyClient(api_key=tavily_key)
        search_response = client.search(
            query=query,
            topic="news",
            max_results=args.max_results,
        )

        results = search_response.get("results", [])
        urls = list(dict.fromkeys(
            str(result.get("url", "")).strip()
            for result in results
            if str(result.get("url", "")).strip()
        ))

        # Search can return titles/snippets without page text. Extract the
        # selected URLs separately, then combine extracted text with search
        # metadata so each saved document remains traceable to its source.
        extracted_by_url: dict[str, str] = {}
        if urls:
            extraction_response = client.extract(
                urls=urls,
                extract_depth="basic",
                format="text",
            )
            extracted_by_url = {
                str(item.get("url", "")).strip(): str(item.get("raw_content") or "")
                for item in extraction_response.get("results", [])
            }

        for result in results:
            result["raw_content"] = extracted_by_url.get(
                str(result.get("url", "")).strip(), ""
            )

        accepted = []
        skipped = 0
        for result in results:
            if not result.get("url") or not result.get("raw_content"):
                print(f"NOT TRUE — {result.get('title', 'result without extracted text')}")
                skipped += 1
                continue
            verdict = verify_article(groq_client, query, result)
            print(f"{verdict} — {result.get('title', 'Untitled article')}")
            if verdict == "TRUE":
                accepted.append(result)
            else:
                skipped += 1

        saved, save_skipped = save_articles(accepted, query, args.output_dir)
        skipped += save_skipped
    except Exception as exc:
        print(f"News collection or verification failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved {saved} verified article(s) to {args.output_dir}; "
        f"filtered {skipped} irrelevant, unverified, or unextractable result(s)."
    )
    if saved == 0:
        print("No articles passed relevance and independent verification.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
