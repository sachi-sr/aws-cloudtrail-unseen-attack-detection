
"""
Dataset loading utilities for AWS CloudTrail research.

Supports:
- Standard JSON files
- JSON arrays
- JSON objects
- CloudTrail-style Records wrappers
- JSON Lines (.jsonl) files
- Recursive directory loading
"""

import json
from pathlib import Path
from typing import Any


def load_json_file(filepath: str | Path) -> list[dict[str, Any]]:
    

    filepath = Path(filepath)
    records = []

    # First attempt: standard JSON
    try:
        with filepath.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            records.extend(data)

        elif isinstance(data, dict):

            # Handle CloudTrail-style Records wrapper
            if isinstance(data.get("Records"), list):
                records.extend(data["Records"])

            else:
                records.append(data)

        return records

    except json.JSONDecodeError:

        # Second attempt: JSON Lines
        with filepath.open("r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                line = line.strip()

                if not line:
                    continue

                try:
                    records.append(json.loads(line))

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {filepath}, "
                        f"line {line_number}"
                    ) from error

    return records


def load_dataset_folder(folder: str | Path) -> list[dict[str, Any]]:
    """
    Recursively load all JSON and JSONL files from a directory.

    JSON files are loaded first, followed by JSONL files.

    Files within each group are processed in sorted path order
    to make loading deterministic.
    """

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, received: {folder}"
        )

    all_records = []

    # Discover JSON files recursively
    json_files = sorted(folder.rglob("*.json"))

    # Discover JSON Lines files recursively
    jsonl_files = sorted(folder.rglob("*.jsonl"))

    files = json_files + jsonl_files

    print(f"Files found: {len(files)} in {folder}")

    for filepath in files:

        records = load_json_file(filepath)

        all_records.extend(records)

    return all_records
