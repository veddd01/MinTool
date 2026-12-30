"""Seed deterministic sample data files into a sandbox workspace for manual runs and tests."""

from __future__ import annotations

import csv
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path


def seed_workspace(workspace_dir: str | Path) -> Path:
    """Create sample text, CSV, and SQLite fixtures inside workspace_dir (idempotent)."""
    root = Path(workspace_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    notes_path = root / "notes.txt"
    notes_path.write_text(
        "Project MinTool weekly sync.\n"
        "Contact emails: alice@example.com and bob.smith@example.org.\n"
        "Target latency is under 250ms per tool call.\n"
        "Remember to convert distances from miles to kilometers.\n",
        encoding="utf-8",
    )

    sales_path = root / "sales.csv"
    with sales_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["region", "product", "units", "revenue"])
        writer.writerows(
            [
                ["North", "Widget", 10, 250.0],
                ["North", "Gadget", 5, 300.0],
                ["South", "Widget", 8, 200.0],
                ["South", "Gadget", 12, 720.0],
                ["East", "Widget", 6, 150.0],
                ["West", "Gadget", 4, 240.0],
            ]
        )

    db_path = root / "inventory.db"
    if db_path.exists():
        db_path.unlink()
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE items (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                stock INTEGER NOT NULL,
                unit_price REAL NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO items (id, name, category, stock, unit_price) VALUES (?, ?, ?, ?, ?)",
            [
                (1, "USB-C Cable", "accessories", 120, 9.5),
                (2, "Mechanical Keyboard", "peripherals", 35, 89.0),
                (3, "Wireless Mouse", "peripherals", 60, 42.0),
                (4, "Laptop Stand", "accessories", 25, 34.0),
                (5, "27-inch Monitor", "displays", 15, 299.0),
            ],
        )
        conn.commit()

    # Copies that builder tasks may select; only selected files are mounted into containers.
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True)
    for source in (notes_path, sales_path, db_path):
        target = inputs / source.name
        shutil.copyfile(source, target)
        target.chmod(0o644)  # readable by the unprivileged container user

    return root


if __name__ == "__main__":
    from configs.loader import load_config

    cfg = load_config()
    seeded = seed_workspace(cfg.sandbox.resolve_workspace_dir())
    print(f"Seeded sandbox workspace at: {seeded}")
