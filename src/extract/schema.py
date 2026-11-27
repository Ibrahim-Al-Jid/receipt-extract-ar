"""Field schema for receipt extraction (Phase 1).

A Receipt is the unit both gold labels and model outputs are parsed into,
so scoring compares like with like. Dates are ISO 8601 (YYYY-MM-DD),
currency is ISO 4217, amounts are floats in the receipt's currency.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

FIELDS = ("merchant", "date", "total", "tax", "currency", "line_items")


@dataclass
class LineItem:
    name: str = ""
    qty: Optional[float] = None
    price: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LineItem":
        return cls(
            name=str(d.get("name") or ""),
            qty=_opt_float(d.get("qty")),
            price=_opt_float(d.get("price")),
        )


@dataclass
class Receipt:
    merchant: Optional[str] = None
    date: Optional[str] = None
    total: Optional[float] = None
    tax: Optional[float] = None
    currency: Optional[str] = None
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
            total=_opt_float(d.get("total")),
            tax=_opt_float(d.get("tax")),
            currency=d.get("currency"),
            line_items=[LineItem.from_dict(li) for li in d.get("line_items") or []],
        )


def _opt_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    return float(v)
