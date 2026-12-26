"""Groq agent that exposes current-weather retrieval as a function tool."""

from __future__ import annotations

import json
import re
from typing import TypedDict

from groq import Groq

from tools.weather import get_weather


WEATHER_SYSTEM_PROMPT = (
    "You are a helpful weather assistant. Weather is time-sensitive: never use "
    "training-data memories or invent current conditions. If the user asks for "
    "current, real-time, now, today, local, temperature, humidity, wind, or "
    "weather-at-a-place information, call the get_current_weather tool. If the "
    "location is missing, ask a concise follow-up for the city or coordinates "
    "instead of guessing. Use only the tool response for current conditions, "
    "identify the location and units, and clearly report when live data is "
    "unavailable. Do not present historical values or forecasts as live weather."
)

WEATHER_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": (
                "Fetch current real-time weather for a city or latitude/longitude "
                "coordinates from OpenWeather."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": ["string", "null"],
                        "description": "City name, optionally including country or state.",
                    },
                    "lat": {
                        "type": ["number", "null"],
                        "description": "Latitude for coordinate lookup.",
                    },
                    "lon": {
                        "type": ["number", "null"],
                        "description": "Longitude for coordinate lookup.",
                    },
                    "units": {
                        "type": "string",
                        "enum": ["standard", "metric", "imperial"],
                        "description": "Temperature and measurement units.",
                        "default": "metric",
                    },
                },
                "additionalProperties": False,
                "required": [],
            },
        },
    }
]


class WeatherChatResult(TypedDict):
    answer: str
    tools_used: list[str]


WEATHER_QUESTION_PATTERN = re.compile(
    r"\b("
    r"weather|temperature|humidity|humid|rain|raining|rainfall|snow|snowing|"
    r"wind|windy|sunny|sunrise|sunset|forecast|cloud|cloudy|storm|"
    r"drizzle|hail|fog|foggy|visibility|heat|cold|hot|"
    r"real[- ]?time|current conditions"
    r")\b",
    flags=re.IGNORECASE,
)


def is_weather_question(question: str) -> bool:
    """Return whether a user request should be routed to live weather retrieval."""
    return bool(question.strip() and WEATHER_QUESTION_PATTERN.search(question))


def run_weather_chat(
    question: str,
    api_key: str,
    model: str,
    history: list[dict[str, object]] | None = None,
    attached_context: str = "",
) -> WeatherChatResult:
    """Answer a chat request and expose get_current_weather for live queries."""
    messages = [
        {"role": "system", "content": WEATHER_SYSTEM_PROMPT},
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
            tools=WEATHER_TOOL_SCHEMAS,
            tool_choice="auto",
            max_completion_tokens=1200,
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
                raise RuntimeError("The Groq weather agent returned an empty answer.")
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
            if call.function.name != "get_current_weather":
                raise RuntimeError(
                    "The Groq agent requested an unknown tool: {}".format(
                        call.function.name
                    )
                )
            try:
                arguments = json.loads(call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                unknown = set(arguments) - {"city", "lat", "lon", "units"}
                if unknown:
                    raise ValueError(
                        "Unsupported weather arguments: {}".format(
                            ", ".join(sorted(unknown))
                        )
                    )
                result = get_weather(
                    city=arguments.get("city"),
                    lat=arguments.get("lat"),
                    lon=arguments.get("lon"),
                    units=arguments.get("units", "metric"),
                )
                tools_used.append("get_current_weather")
            except (TypeError, ValueError, RuntimeError) as error:
                result = {"error": str(error)}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": "get_current_weather",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    raise RuntimeError(
        "The Groq weather agent reached the tool-call limit without a final answer."
    )
