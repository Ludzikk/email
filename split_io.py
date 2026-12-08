"""Wczytuje CSV, a z kopii XLSX pobiera zrodlo potrzebne w raportach."""

from pathlib import Path
from zipfile import BadZipFile

import pandas as pd


def read_split_csv(path):
    path = Path(path)
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)
    if "source" in frame:
        return frame

    workbook = path.parent.parent / "xlsx" / f"{path.stem}.xlsx"
    keys = [
        key for key in ("label", "message_id", "subject_length", "message_length", "message_word_count")
        if key in frame
    ]
    try:
        provenance = pd.read_excel(
            workbook, sheet_name="Wiadomosci", keep_default_na=False, dtype=str,
            usecols=lambda column: column == "source" or column in keys,
        )
    except (OSError, ValueError, ImportError, BadZipFile):
        provenance = None

    if provenance is not None and len(frame) == len(provenance) and {"source", *keys} <= set(provenance):
        for key in keys:
            left, right = frame[key], provenance[key]
            if key == "message_id":
                agrees = left.astype("string").equals(right.astype("string"))
            else:
                agrees = pd.to_numeric(left, errors="coerce").astype("Float64").equals(
                    pd.to_numeric(right, errors="coerce").astype("Float64"),
                )
            if not agrees:
                break
        else:
            frame["source"] = provenance["source"].replace("", "nieznane").to_numpy()
            return frame

    print(f"[ZRODLA] Brak zgodnych danych w {workbook.name}. W raportach: nieznane.")
    return frame.assign(source="nieznane")
