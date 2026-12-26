"""Fetch real-time news data from News API."""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Any

import requests

from tools.secrets import get_secret


EVERYTHING_URL = "https://newsapi.org/v2/everything"
TOP_HEADLINES_URL = "https://newsapi.org/v2/top-headlines"


def get_news(
    query: str | None = None,
    *,
    category: str | None = None,
    country: str | None = None,
    language: str | None = None,
    page_size: int = 10,
    sort_by: str = "publishedAt",
) -> dict[str, Any]:
    """Return normalized current news articles for a query or headline filters."""
    api_key = get_secret("NEWS_API_KEY")
    if not api_key:
        raise RuntimeError("NEWS_API_KEY is missing. Add NEWS_API_KEY to .env.")

    if page_size < 1 or page_size > 100:
        raise ValueError("page_size must be between 1 and 100.")
    if sort_by not in {"relevancy", "popularity", "publishedAt"}:
        raise ValueError("sort_by must be 'relevancy', 'popularity', or 'publishedAt'.")

    if query:
        url = EVERYTHING_URL
        params: dict[str, Any] = {
            "q": query,
            "pageSize": page_size,
            "sortBy": sort_by,
        }
        if language:
            params["language"] = language
    else:
        url = TOP_HEADLINES_URL
        params = {"pageSize": page_size}
        if category:
            params["category"] = category
        if country:
            params["country"] = country
        if not category and not country:
            raise ValueError("Provide a search query or at least a country/category.")

    response = requests.get(
        url,
        headers={"X-Api-Key": api_key},
        params=params,
        timeout=15,
    )

    if response.status_code == 401:
        raise RuntimeError("The News API key is invalid.")
    if response.status_code == 429:
        raise RuntimeError("The News API rate limit was exceeded.")
    if response.status_code >= 400:
        try:
            message = response.json().get("message", response.text)
        except ValueError:
            message = response.text
        raise RuntimeError("News API request failed: {}".format(message))

    try:
        data = response.json()
    except ValueError as error:
        raise RuntimeError("News API returned invalid JSON.") from error

    articles = []
    for article in data.get("articles", []):
        published_at = article.get("publishedAt")
        articles.append(
            {
                "title": article.get("title"),
                "description": article.get("description"),
                "source": (article.get("source") or {}).get("name"),
                "author": article.get("author"),
                "published_at": published_at,
                "url": article.get("url"),
                "image_url": article.get("urlToImage"),
                "content": article.get("content"),
            }
        )

    return {
        "status": data.get("status"),
        "total_results": data.get("totalResults"),
        "returned_count": len(articles),
        "query": query,
        "category": category,
        "country": country,
        "language": language,
        "articles": articles,
        "retrieved_at": datetime.utcnow().isoformat() + "Z",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Get real-time news")
    parser.add_argument("query", nargs="?", help="Topic or keywords")
    parser.add_argument("--category", help="News category")
    parser.add_argument("--country", help="Two-letter country code")
    parser.add_argument("--language", help="Two-letter language code")
    parser.add_argument("--page-size", type=int, default=10)
    parser.add_argument(
        "--sort",
        choices=["relevancy", "popularity", "publishedAt"],
        default="publishedAt",
    )
    args = parser.parse_args()

    result = get_news(
        args.query,
        category=args.category,
        country=args.country,
        language=args.language,
        page_size=args.page_size,
        sort_by=args.sort,
    )
    for article in result["articles"]:
        print(
            "{published_at} | {source} | {title}\n{description}\n{url}\n".format(
                **article
            )
        )


if __name__ == "__main__":
    main()