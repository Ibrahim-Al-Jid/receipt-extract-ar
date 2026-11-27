"""Adapter from ReceiptSense/CORU publisher formats to our Receipt schema.

Grounded in the actual published files (checked 2026-11-28):

- IE/{train,val,test}.csv: item-level extraction rows with columns
  Item_Name, class, Brand, Weight, Number of units, Size of units, Price,
  T.Price, Pack, Unit. One row per item, Arabic-English mixed values.
  Maps to our line_items (name=Item_Name, qty=Number of units,
  price=T.Price when present else Price).

- Receipt/{train,val,test}.zip: receipt-level key information
  (merchant, date, total per the paper). These are zip archives; the exact
  annotation schema is verified only after download, so receipt-level
  mapping is intentionally left out until then. Do not guess it.

Only fields we have verified map here; everything else stays None.
"""
from __future__ import annotations

import csv
from typing import Iterable, List

from .schema import LineItem
from .normalize import normalize_amount


def line_items_from_ie_rows(rows: Iterable[dict]) -> List[LineItem]:
    items = []
    for r in rows:
        price = normalize_amount(r.get("T.Price")) or normalize_amount(r.get("Price"))
        items.append(LineItem(
            name=(r.get("Item_Name") or "").strip(),
            qty=normalize_amount(r.get("Number of units")),
            price=price,
        ))
    return items


def load_ie_csv(path: str) -> List[LineItem]:
    with open(path, newline="", encoding="utf-8") as f:
        return line_items_from_ie_rows(csv.DictReader(f))
