"""Acquire the fixed VIRAL-50K reconstruction, expansion pilot and E10 holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

DATASET = "datasocial/tiktok-5.6B-videos"
REVISION = "a466d03349b4afa490ac8906c8b5d17f6006abc0"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data"
DEVELOPMENT_MONTHS = [f"2025-{month:02d}" for month in range(1, 6)]
HOLDOUT_MONTHS = [f"2025-{month:02d}" for month in range(9, 12)]
SCALE_HOLDOUT_MONTHS = ["2025-12", "2026-01", "2026-02"]
REFINED_HOLDOUT_MONTHS = ["2026-03", "2026-04", "2026-05"]
COLUMNS = ["video_id", "posted_at", "stats_updated_at", "type", "duration_ms",
           "country", "language", "caption", "views"]


def get_range(session, url, start, end=None):
    boundary = f"{start}-{end}" if end is not None else str(start)
    for attempt in range(5):
        try:
            with session.get(url, params={"download": "true", "range": boundary},
                             headers={"Range": f"bytes={boundary}"},
                             timeout=(15, 40), stream=True) as response:
                response.raise_for_status()
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                     response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not match:
                    raise ValueError("Expected a bounded HTTP 206 response")
                first, last, size = map(int, match.groups())
                expected = (start, end) if end is not None else (size + start, size - 1)
                if (first, last) != expected:
                    raise ValueError(f"Incorrect range: {match.group()}")
                content = response.content
                if len(content) != last - first + 1:
                    raise ValueError("Incomplete parquet range")
                return first, size, content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def load_footer(session, url, handle):
    offset, size, data = get_range(session, url, -65536)
    if data[-4:] != b"PAR1":
        raise ValueError("Unexpected parquet trailer")
    length = struct.unpack("<I", data[-8:-4])[0] + 8
    if length > len(data):
        offset, _, data = get_range(session, url, -length)
    handle.write(b"PAR1")
    handle.seek(offset)
    handle.write(data)
    handle.truncate(size)
    handle.flush()
    return pq.ParquetFile(handle)


def download_group(session, url, handle, parquet, index):
    group = parquet.metadata.row_group(index)
    chunks = []
    for i in range(group.num_columns):
        column = group.column(i)
        if column.path_in_schema in COLUMNS:
            starts = [column.data_page_offset, column.dictionary_page_offset]
            start = min(offset for offset in starts if offset is not None)
            chunks.append((start, start + column.total_compressed_size - 1))
    ranges = []
    for start, end in sorted(chunks):
        if ranges and start <= ranges[-1][1] + 196608:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    for start, end in ranges:
        offset, _, data = get_range(session, url, start, end)
        handle.seek(offset)
        handle.write(data)
    handle.flush()
    return parquet.read_row_group(index, columns=COLUMNS)


def legacy_indices():
    """The first 10k draws of the notebook's 20k streaming shuffle."""
    rng = np.random.default_rng(42)
    buffer = np.arange(20000)
    rows = []
    for index, slot in enumerate(rng.integers(0, len(buffer), size=10000)):
        rows.append(buffer[slot])
        buffer[slot] = len(buffer) + index
    return rows


def save_table(table, destination):
    temporary = destination.with_suffix(".tmp")
    pq.write_table(table, temporary)
    temporary.replace(destination)


def sample_month(work):
    month, output, mode = work
    path = output / f"{mode}-{month}.parquet"
    manifest = path.with_suffix(".json")
    if path.exists() and manifest.exists():
        return pd.read_parquet(path), json.loads(manifest.read_text())

    url = f"{BASE}/{month}.parquet"
    with requests.Session() as session, tempfile.TemporaryFile(dir=output) as sparse:
        parquet = load_footer(session, url, sparse)
        schema = {field.name: str(field.type) for field in parquet.schema_arrow}
        metadata = parquet.metadata
        if mode == "legacy":
            selected = legacy_indices()
            groups = []
            rows = 0
            while rows <= max(selected):
                group = len(groups)
                groups.append(group)
                rows += metadata.row_group(group).num_rows
            tables = [download_group(session, url, sparse, parquet, g) for g in groups]
            sample = pa.concat_tables(tables).take(selected)
        else:
            rng = np.random.default_rng(20261209 + int(month.replace("-", "")))
            # Skip the first group for expansion, where the legacy streaming buffer begins.
            start_group = 1 if mode == "expansion" else 0
            # Spread groups through the file, including geographic blocks away from its start.
            groups = sorted(int(rng.choice(block)) for block in np.array_split(
                np.arange(start_group, metadata.num_row_groups - 1), 4))
            per_group = {"expansion": 5500, "refined-holdout": 3500}.get(mode, 2000)
            tables = []
            for group in groups:
                table = download_group(session, url, sparse, parquet, group)
                indices = np.sort(rng.choice(len(table), size=per_group, replace=False))
                tables.append(table.take(indices))
            sample = pa.concat_tables(tables)

    save_table(sample, path)
    info = {"month": month, "groups": groups, "rows": len(sample), "schema": schema,
            "total_row_groups": metadata.num_row_groups}
    manifest.write_text(json.dumps(info, indent=2))
    print(mode, month, groups, len(sample), flush=True)
    return sample.to_pandas(), info


def id_digest(frame):
    ids = "\n".join(str(value) for value in frame["video_id"])
    return hashlib.sha256(ids.encode()).hexdigest()


def acquire(mode, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    months = {"holdout": HOLDOUT_MONTHS, "scale-holdout": SCALE_HOLDOUT_MONTHS,
              "refined-holdout": REFINED_HOLDOUT_MONTHS}.get(
        mode, DEVELOPMENT_MONTHS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(sample_month, [(month, output, mode) for month in months]))
    frame = pd.concat([result[0] for result in results], ignore_index=True)
    destination = output / f"{mode}.parquet"
    save_table(pa.Table.from_pandas(frame, preserve_index=False), destination)
    manifest = {"source": DATASET, "revision": REVISION, "mode": mode,
                "raw_rows": len(frame), "ordered_id_sha256": id_digest(frame),
                "months": [result[1] for result in results]}
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(destination, len(frame), manifest["ordered_id_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["legacy", "holdout", "expansion", "scale-holdout", "refined-holdout"])
    parser.add_argument("--output", type=Path, default=Path("research_data"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    acquire(args.mode, args.output, args.workers)


if __name__ == "__main__":
    main()
