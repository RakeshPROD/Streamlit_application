"""Tests for exact workbook-name validation and workbook joins."""

import pandas as pd

from agents.excel_chat_agent import (
    anti_join_workbook,
    inner_join_workbook,
    join_workbook,
    join_result_tables,
    right_join_workbook,
)


def sample_frames() -> dict[str, pd.DataFrame]:
    return {
        "order_items": pd.DataFrame(
            {
                "order_id": [1001, 1002, 1003],
                "product_id": [101, 102, 999],
                "quantity": [1, 1, 1],
            }
        ),
        "orders": pd.DataFrame(
            {"order_id": [1001, 1002], "customer_id": [1, 2]}
        ),
        "customers": pd.DataFrame(
            {"customer_id": [1, 2], "customer_name": ["A", "B"]}
        ),
        "products": pd.DataFrame(
            {"product_id": [101, 102], "product_name": ["Laptop", "Mobile"]}
        ),
        "payments": pd.DataFrame(
            {"order_id": [1001, 1002, 1004], "amount": [100, 200, 400]}
        ),
        "shipments": pd.DataFrame(
            {
                "order_id": [1001, 1002, 1005],
                "shipment_status": ["Delivered", "Delivered", "In transit"],
            }
        ),
    }


def test_inner_join_returns_common_order_data() -> None:
    frames = sample_frames()
    joined = inner_join_workbook(frames)
    assert len(joined) == 2
    assert set(["order_id", "customer_id", "product_id"]).issubset(joined.columns)


def test_left_and_right_join_types_are_applied_to_workbook_chain() -> None:
    frames = sample_frames()

    left = join_workbook(frames, "left")
    right = join_workbook(frames, "right")

    assert 1003 in left["order_id"].values
    assert 1005 in right["order_id"].values
    assert len(left) == 3
    assert len(right) == 3


def test_right_join_returns_right_outer_join_result() -> None:
    joined = right_join_workbook(sample_frames())

    assert 1005 in joined["order_id"].values
    unmatched = joined.loc[joined["order_id"] == 1005].iloc[0]
    assert pd.isna(unmatched["customer_id"])
    assert pd.isna(unmatched["product_id"])


def test_join_result_tables_contains_separate_join_tabs() -> None:
    tables = join_result_tables(sample_frames())

    assert list(tables) == ["Left_Join", "Right_Join", "Left_Anti", "Right_Anti"]
    assert 1003 in tables["Left_Join"]["order_id"].values
    assert 1005 in tables["Right_Join"]["order_id"].values
    assert "_join_relationship" in tables["Left_Anti"].columns
    assert "_join_relationship" in tables["Right_Anti"].columns


def test_left_anti_join_returns_unmatched_left_rows_per_relationship() -> None:
    results = anti_join_workbook(sample_frames(), "left_anti")

    assert list(results) == [
        "Anti_1_orders",
        "Anti_2_customers",
        "Anti_3_products",
        "Anti_4_payments",
        "Anti_5_shipments",
    ]
    assert [len(result) for result in results.values()] == [1, 1, 1, 1, 1]
    assert results["Anti_1_orders"]["order_id"].tolist() == [1003]


def test_right_anti_join_returns_unmatched_right_rows_per_relationship() -> None:
    results = anti_join_workbook(sample_frames(), "right_anti")

    assert len(results["Anti_1_orders"]) == 0
    assert len(results["Anti_4_payments"]) == 1
    assert results["Anti_4_payments"]["amount"].tolist() == [400]
    assert len(results["Anti_5_shipments"]) == 1
    assert results["Anti_5_shipments"]["shipment_status"].tolist() == ["In transit"]
