from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from common import CIC_DAYS, PREPROCESSED_DIR


REQUIRED_COLUMNS = {"Time", "Src IP", "Dst IP", "Src Port", "Dst Port", "Size", "TP"}


def validate_file(path: Path) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if not path.exists():
        return False, [f"missing file: {path.name}"]

    lf = pl.scan_parquet(path)
    schema_names = set(lf.collect_schema().names())
    missing = REQUIRED_COLUMNS.difference(schema_names)
    if missing:
        issues.append(f"missing required columns: {sorted(missing)}")
        return False, issues

    summary = lf.select(
        pl.len().alias("rows"),
        pl.col("Time").null_count().alias("time_nulls"),
        pl.col("Src IP").null_count().alias("src_ip_nulls"),
        pl.col("Dst IP").null_count().alias("dst_ip_nulls"),
        pl.col("Src Port").null_count().alias("src_port_nulls"),
        pl.col("Dst Port").null_count().alias("dst_port_nulls"),
        pl.col("Size").null_count().alias("size_nulls"),
        ((pl.col("Src Port") < 0) | (pl.col("Src Port") > 65535)).sum().alias("src_port_oob"),
        ((pl.col("Dst Port") < 0) | (pl.col("Dst Port") > 65535)).sum().alias("dst_port_oob"),
        (pl.col("Size") < 0).sum().alias("negative_size"),
        pl.col("Time").min().alias("min_time"),
        pl.col("Time").max().alias("max_time"),
    ).collect()

    row = summary.row(0, named=True)
    if row["rows"] == 0:
        issues.append("empty parquet (0 rows)")
    for key in ["time_nulls", "src_ip_nulls", "dst_ip_nulls", "src_port_nulls", "dst_port_nulls", "size_nulls"]:
        if row[key] > 0:
            issues.append(f"{key}={row[key]}")
    if row["src_port_oob"] > 0:
        issues.append(f"src_port_oob={row['src_port_oob']}")
    if row["dst_port_oob"] > 0:
        issues.append(f"dst_port_oob={row['dst_port_oob']}")
    if row["negative_size"] > 0:
        issues.append(f"negative_size={row['negative_size']}")

    tp_values = lf.select(pl.col("TP").drop_nulls().unique().sort()).collect()["TP"].to_list()
    if "TCP" not in tp_values:
        issues.append("TP does not include TCP")

    print(
        f"{path.name}: rows={row['rows']}, nulls(Time/SrcIP/DstIP/SrcPort/DstPort/Size)="
        f"{row['time_nulls']}/{row['src_ip_nulls']}/{row['dst_ip_nulls']}/{row['src_port_nulls']}/{row['dst_port_nulls']}/{row['size_nulls']}, "
        f"TP={tp_values}, time_range=[{row['min_time']} .. {row['max_time']}]"
    )
    return len(issues) == 0, issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate packet parquet integrity before preprocessing.")
    parser.add_argument("--days", nargs="+", default=CIC_DAYS)
    args = parser.parse_args()

    packets_dir = PREPROCESSED_DIR / "packets"
    all_ok = True
    for day in args.days:
        path = packets_dir / Path(day).with_suffix(".parquet")
        ok, issues = validate_file(path)
        if not ok:
            all_ok = False
            print(f"  [INVALID] {day}:")
            for issue in issues:
                print(f"    - {issue}")

    if not all_ok:
        raise SystemExit(1)
    print("All packet parquet files passed validation.")


if __name__ == "__main__":
    main()
