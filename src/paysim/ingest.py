"""
Bronze layer: stream a raw PaySim-style file into typed Parquet with lineage ids.

The source is read in fixed-size blocks with PyArrow, so memory stays bounded no
matter how large the file is. Rows keep their original file order and receive a
monotonically increasing `row_id`, which every later layer carries for lineage.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

RAW_SCHEMA: dict[str, pa.DataType] = {
    "step": pa.int32(),
    "type": pa.string(),
    "amount": pa.float64(),
    "nameOrig": pa.string(),
    "oldbalanceOrg": pa.float64(),
    "newbalanceOrig": pa.float64(),
    "nameDest": pa.string(),
    "oldbalanceDest": pa.float64(),
    "newbalanceDest": pa.float64(),
    "isFraud": pa.int8(),
    "isFlaggedFraud": pa.int8(),
}
REQUIRED = [c for c in RAW_SCHEMA if c not in ("isFraud", "isFlaggedFraud")]
OPTIONAL_INT = {"isFraud": 0, "isFlaggedFraud": 0}


class IngestError(ValueError):
    """The source file is missing, unreadable or not PaySim-shaped."""


def fingerprint(path: Path, chunk: int = 1 << 23) -> dict:
    """SHA-256, size and name of the source file (drives incremental re-runs)."""
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def detect_columns(path: Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() in (".parquet", ".pq"):
        return list(pq.ParquetFile(path).schema_arrow.names)
    with open(path, encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    sep = "\t" if header.count("\t") > header.count(",") else ","
    return [h.strip().strip('"') for h in header.strip().split(sep)]


def is_paysim_shaped(columns: list[str]) -> bool:
    cols = set(columns)
    return set(REQUIRED) <= cols


def _batches(path: Path, block_size: int):
    if path.suffix.lower() in (".parquet", ".pq"):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=500_000):
            yield batch
        return
    header = detect_columns(path)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    types = {k: v for k, v in RAW_SCHEMA.items() if k in header}
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=block_size),
        parse_options=pacsv.ParseOptions(delimiter=sep),
        convert_options=pacsv.ConvertOptions(column_types=types, include_columns=list(types)),
    )
    yield from reader


def _conform(batch: pa.RecordBatch, offset: int) -> pa.Table:
    table = pa.Table.from_batches([batch])
    cols = {}
    for name, dtype in RAW_SCHEMA.items():
        if name in table.column_names:
            cols[name] = table[name].cast(dtype, safe=False)
        elif name in OPTIONAL_INT:
            cols[name] = pa.array(np.full(table.num_rows, OPTIONAL_INT[name], dtype=np.int8))
    rid = pa.array(np.arange(offset, offset + table.num_rows, dtype=np.int64))
    return pa.table({"row_id": rid, **cols})


def write_bronze(source: Path, out: Path, block_size: int = 1 << 26) -> dict:
    """Stream `source` (CSV/TSV/Parquet) into `out` Parquet; returns row and label facts."""
    source, out = Path(source), Path(out)
    if not source.exists():
        raise IngestError(f"Source file not found: {source}")
    columns = detect_columns(source)
    missing = [c for c in REQUIRED if c not in columns]
    if missing:
        raise IngestError(f"Not a PaySim-shaped file - missing column(s): {missing}")
    has_labels = "isFraud" in columns

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.parquet")
    writer, offset = None, 0
    try:
        for batch in _batches(source, block_size):
            table = _conform(batch, offset)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table, row_group_size=500_000)
            offset += table.num_rows
    except pa.ArrowInvalid as exc:
        raise IngestError(f"Could not parse {source.name}: {exc}") from exc
    finally:
        if writer is not None:
            writer.close()
    if offset == 0:
        tmp.unlink(missing_ok=True)
        raise IngestError(f"{source.name} contains no rows.")
    os.replace(tmp, out)
    return {"rows": offset, "has_labels": has_labels, "columns": columns}
