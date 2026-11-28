"""Field schema for receipt extraction (Phase 1).

A Receipt is the unit both gold labels and model outputs are parsed into,
so scoring compares like with like. Dates are ISO 8601 (YYYY-MM-DD),
currency is ISO 4217, amounts are floats in the receipt's currency.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

FIELDS = ("merchant", "date", "total", "tax", "currency", "receipt_no", "line_items")


@dataclass
class LineItem:
    name: str = ""
    qty: Any = None   # raw as extracted/labelled; normalisation parses it
    price: Any = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LineItem":
        return cls(
            name=str(d.get("name") or ""),
            qty=d.get("qty"),
            price=d.get("price"),
        )


@dataclass
class Receipt:
    merchant: Optional[str] = None
    date: Optional[str] = None
    total: Any = None  # raw as extracted/labelled; normalisation parses it
    tax: Any = None
    currency: Optional[str] = None
    receipt_no: Optional[str] = None   # CORU labels this field "no"
    line_items: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["line_items"] = [
            li.to_dict() if isinstance(li, LineItem) else li for li in self.line_items
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Receipt":
        return cls(
            merchant=d.get("merchant"),
            date=d.get("date"),
            total=d.get("total"),
            tax=d.get("tax"),
            currency=d.get("currency"),
            receipt_no=d.get("receipt_no"),
            line_items=[LineItem.from_dict(li) for li in d.get("line_items") or []],
        )
