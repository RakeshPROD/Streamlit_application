"""Groq agent that exposes real-time news retrieval as a function tool."""

from __future__ import annotations

import json
import re
from typing import TypedDict

from groq import Groq

from tools.news import get_news


NEWS_SYSTEM_PROMPT = (
    "You are a news assistant focused on current information. News is "
    "time-sensitive: never use training-data memories to invent recent events, "
    "headlines, publication dates, or article details. When the user asks for "
    "current, latest, live, breaking, today's, real-time, recent, today's "
    "headlines, or news about a topic, call the get_live_news tool. If a topic "
    "is missing but a country or category is not specified, ask for the topic "
    "instead of guessing. Use only the tool response for facts and clearly "
    "separate headlines from summaries. Include the source name and article URL "
    "when available. If no articles are returned or the API fails, say that "
    "current news could not be retrieved."
)

NEWS_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_live_news",
            "description": (
                "Fetch current and recently published news articles from News API "
                "by topic, category, country, or language."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": ["string", "null"],
                        "description": "Topic or keywords, for example 'artificial intelligence'.",
                    },
                    "category": {
                        "type": ["string", "null"],
                        "description": "Optional top-headlines category.",
                    },
                    "country": {
                        "type": ["string", "null"],
                        "description": "Optional two-letter country code, for example 'us'.",
                    },
                    "language": {
                        "type": ["string", "null"],
                        "description": "Optional two-letter language code, for example 'en'.",
                    },
                    "page_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Maximum number of articles to return.",
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevancy", "popularity", "publishedAt"],
                        "default": "publishedAt",
                    },
                },
                "additionalProperties": False,
                "required": [],
            },
        },
    }
]


class NewsChatResult(TypedDict):
    answer: str
    tools_used: list[str]


NEWS_QUESTION_PATTERN = re.compile(
    r"\b("
    r"news|headlines|headline|breaking|latest|recent|today.{0,20}(news|headline)|"
    r"real[- ]?time.{0,20}(news|headline)|current.{0,20}(news|headline)|"
    r"what.{0,20}(happening|happened|news)|updates?"
    r")\b",
    flags=re.IGNORECASE,
)


def is_news_question(question: str) -> bool:
    """Return whether a user request should be routed to live news retrieval."""
    return bool(question.strip() and NEWS_QUESTION_PATTERN.search(question))


def run_news_chat(
    question: str,
    api_key: str,
    model: str,
    history: list[dict[str, object]] | None = None,
    attached_context: str = "",
) -> NewsChatResult:
    """Answer a chat request and expose get_live_news for live news queries."""
    messages = [
        {"role": "system", "content": NEWS_SYSTEM_PROMPT},
        *[
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in (history or [])
            if message.get("role") in {"user", "assistant"}
        ],
    ]
    user_content = question
    if attached_context:
        user_content += "\n\nAttached context:\n{}".format(attached_context)
    messages.append({"role": "user", "content": user_content})

    client = Groq(api_key=api_key)
    tools_used: list[str] = []

    for _ in range(5):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=NEWS_TOOL_SCHEMAS,
            tool_choice="auto",
            max_completion_tokens=1600,
            **(
                {"reasoning_effort": "low"}
                if model.startswith("openai/gpt-oss")
                else {}
            ),
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            answer = message.content or ""
            if not answer.strip():
                raise RuntimeError("The Groq news agent returned an empty answer.")
            return {"answer": answer, "tools_used": tools_used}

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            }
        )

        for call in tool_calls:
            if call.function.name != "get_live_news":
                raise RuntimeError(
                    "The Groq agent requested an unknown tool: {}".format(
                        call.function.name
                    )
                )
            try:
                arguments = json.loads(call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                unknown = set(arguments) - {
                    "query",
                    "category",
                    "country",
                    "language",
                    "page_size",
                    "sort_by",
                }
                if unknown:
                    raise ValueError(
                        "Unsupported news arguments: {}".format(
                            ", ".join(sorted(unknown))
                        )
                    )
                result = get_news(
                    query=arguments.get("query"),
                    category=arguments.get("category"),
                    country=arguments.get("country"),
                    language=arguments.get("language"),
                    page_size=arguments.get("page_size", 10),
                    sort_by=arguments.get("sort_by", "publishedAt"),
                )
                tools_used.append("get_live_news")
            except (TypeError, ValueError, RuntimeError) as error:
                result = {"error": str(error)}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": "get_live_news",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    raise RuntimeError(
        "The Groq news agent reached the tool-call limit without a final answer."
    )
