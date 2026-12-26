"""Groq agent for joining and explaining data from Book1.xlsx."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Literal, TypedDict

import pandas as pd
from groq import Groq


DESKTOP_FILE_NAME = "Book1.xlsx"
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[1] / "excel_workbook_output"
OUTPUT_WORKBOOK = OUTPUT_DIRECTORY / "common_join_output.xlsx"
JoinType = Literal["inner", "left", "right", "left_anti", "right_anti"]


class AgentResult(TypedDict):
    answer: str
    source_file: str
    joined_rows: int
    output_file: str


def find_desktop_workbook() -> Path:
    """Require exactly Book1.xlsx on a Desktop location; reject every other name."""
    candidates = [
        Path.home() / "OneDrive" / "Desktop" / DESKTOP_FILE_NAME,
        Path.home() / "Desktop" / DESKTOP_FILE_NAME,
        Path("C:/Users/Public/Desktop") / DESKTOP_FILE_NAME,
    ]
    matches = [path for path in candidates if path.is_file()]
    if matches:
        return matches[0]

    desktop_folders = [
        Path.home() / "OneDrive" / "Desktop",
        Path.home() / "Desktop",
        Path("C:/Users/Public/Desktop"),
    ]
    found_names = sorted(
        {
            path.name
            for folder in desktop_folders
            if folder.is_dir()
            for path in folder.iterdir()
            if path.is_file()
        }
    )
    if found_names:
        raise FileNotFoundError(
            "Rejected: Book1.xlsx was not found. Desktop files: "
            + ", ".join(found_names)
        )
    raise FileNotFoundError("Rejected: Book1.xlsx was not found on the Desktop.")


def clean_column_name(column: object) -> str:
    return str(column).strip().removeprefix("# ").strip()


def load_workbook(source_file: Path) -> dict[str, pd.DataFrame]:
    sheets = pd.read_excel(source_file, sheet_name=None, engine="openpyxl")
    return {
        str(name).strip(): frame.rename(columns={column: clean_column_name(column) for column in frame.columns})
        for name, frame in sheets.items()
    }


def _validate_workbook_frames(frames: dict[str, pd.DataFrame]) -> None:
    required = {"order_items", "orders", "customers", "products", "payments", "shipments"}
    missing = required - set(frames)
    if missing:
        raise ValueError("Missing required sheets: " + ", ".join(sorted(missing)))


def _join_steps() -> list[tuple[str, str, tuple[str, str]]]:
    return [
        ("orders", "order_id", ("_order_items", "_orders")),
        ("customers", "customer_id", ("", "_customers")),
        ("products", "product_id", ("", "_products")),
        ("payments", "order_id", ("", "_payments")),
        ("shipments", "order_id", ("", "_shipments")),
    ]


def _merge_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str,
    how: JoinType,
    suffixes: tuple[str, str] = ("", "_right"),
) -> pd.DataFrame:
    if how in ("inner", "left", "right"):
        return left.merge(right, on=on, how=how, suffixes=suffixes)
    if how not in ("left_anti", "right_anti"):
        raise ValueError(f"Unsupported join type: {how}")

    indicator = "_join_source"
    while indicator in left.columns or indicator in right.columns:
        indicator += "_"

    if how == "left_anti":
        merged = left.merge(
            right,
            on=on,
            how="left",
            indicator=indicator,
            suffixes=suffixes,
        )
        return merged.loc[merged[indicator] == "left_only", left.columns]

    merged = right.merge(
        left,
        on=on,
        how="left",
        indicator=indicator,
        suffixes=("", "_left"),
    )
    return merged.loc[merged[indicator] == "left_only", right.columns]


def anti_join_workbook(
    frames: dict[str, pd.DataFrame],
    how: Literal["left_anti", "right_anti"],
) -> dict[str, pd.DataFrame]:
    """Return unmatched rows separately for each relationship in the workbook chain."""
    _validate_workbook_frames(frames)
    current = frames["order_items"].copy()
    unmatched: dict[str, pd.DataFrame] = {}

    for index, (right_name, key, suffixes) in enumerate(_join_steps(), start=1):
        right = frames[right_name].copy()
        unmatched[f"Anti_{index}_{right_name}"] = _merge_frames(
            current, right, key, how, suffixes
        )
        current = current.merge(right, on=key, how="left", suffixes=suffixes)

    return unmatched


def _combine_anti_results(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    combined = [
        frame.assign(_join_relationship=relationship)
        for relationship, frame in results.items()
    ]
    return pd.concat(combined, ignore_index=True, sort=False)


def join_workbook(frames: dict[str, pd.DataFrame], how: JoinType = "inner") -> pd.DataFrame:
    """Join all workbook sheets using one join type at every step."""
    _validate_workbook_frames(frames)
    if how in ("left_anti", "right_anti"):
        return _combine_anti_results(anti_join_workbook(frames, how))
    if how not in ("inner", "left", "right"):
        raise ValueError(f"Unsupported join type: {how}")

    joined = frames["order_items"].copy()
    for right_name, key, suffixes in _join_steps():
        joined = joined.merge(
            frames[right_name],
            on=key,
            how=how,
            suffixes=suffixes,
        )
    return joined.drop_duplicates()


def inner_join_workbook(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Preserve the original inner-join entry point."""
    return join_workbook(frames, "inner")


def right_join_workbook(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the workbook chain using right outer joins."""
    return join_workbook(frames, "right")


def join_result_tables(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build the four dedicated result tables for the workbook."""
    _validate_workbook_frames(frames)
    return {
        "Left_Join": join_workbook(frames, "left"),
        "Right_Join": join_workbook(frames, "right"),
        "Left_Anti": join_workbook(frames, "left_anti"),
        "Right_Anti": join_workbook(frames, "right_anti"),
    }


def prepare_joined_output(
    join_type: JoinType = "right",
    source_file: Path | None = None,
) -> tuple[Path, pd.DataFrame]:
    desktop_file = source_file or find_desktop_workbook()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    staging_file = OUTPUT_DIRECTORY / DESKTOP_FILE_NAME
    shutil.copy2(desktop_file, staging_file)
    frames = load_workbook(staging_file)
    result_tables = join_result_tables(frames)
    joined = join_workbook(frames, join_type)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_WORKBOOK, engine="openpyxl") as writer:
        joined.to_excel(writer, sheet_name="Common_Data", index=False)
        for sheet_name, frame in result_tables.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
        for sheet_name, frame in frames.items():
            safe_name = sheet_name[:31]
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    return desktop_file, joined


def run_excel_chat(
    question: str,
    api_key: str,
    model: str = "openai/gpt-oss-120b",
    join_type: JoinType = "right",
    source_file: Path | None = None,
) -> AgentResult:
    source_file, joined = prepare_joined_output(join_type, source_file=source_file)
    preview = joined.head(30).fillna("").to_json(orient="records", date_format="iso")
    columns = ", ".join(str(column) for column in joined.columns)
    system_prompt = (
        "You are an Excel data agent. Answer only from the provided joined workbook "
        "data and its preview. State that data may be incomplete if the user asks "
        "about records outside the preview. Do not claim to have changed the "
        "source workbook. Explain joins clearly."
    )
    user_prompt = (
        "The source file is Book1.xlsx.\n"
        f"Selected join type: {join_type}.\n"
        "The join keys are: order_id joins order_items, orders, payments, and "
        "shipments; customer_id joins orders to customers; product_id joins "
        "order_items to products. Anti-join results are separated by relationship.\n"
        f"Joined row count: {len(joined)}.\n"
        f"Common_Data columns: {columns}\n"
        f"Preview: {preview}\n\n"
        f"User question: {question}"
    )
    response = Groq(api_key=api_key).chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=1200,
        **({"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}),
    )
    answer = response.choices[0].message.content or ""
    if not answer.strip():
        raise RuntimeError("The Groq agent returned an empty answer.")
    return {
        "answer": answer,
        "source_file": str(source_file),
        "joined_rows": len(joined),
        "output_file": str(OUTPUT_WORKBOOK),
    }
