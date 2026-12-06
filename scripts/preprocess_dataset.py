from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
import numpy as np
import polars as pl
from scapy.all import IP, TCP
from scapy.utils import PcapReader
from tqdm.auto import tqdm

from common import CIC_DAYS, LABEL_MAPS, PREPROCESSED_DIR, RAW_DIR, label_rules_fingerprint, seed_everything


def read_pcap(path: Path) -> pl.DataFrame:
    packets: list[dict[str, object]] = []
    with PcapReader(str(path)) as reader:
        for packet in tqdm(reader, desc=f"Reading {path.name}"):
            if IP not in packet or TCP not in packet:
                continue
            packets.append(
                {
                    "Time": int(packet.time * 10**9),
                    "Src IP": packet[IP].src,
                    "Dst IP": packet[IP].dst,
                    "Src Port": int(packet[TCP].sport),
                    "Dst Port": int(packet[TCP].dport),
                    "Size": int(len(packet[TCP].payload)),
                    "TP": "TCP",
                }
            )
    if not packets:
        return pl.DataFrame(schema={"Time": pl.Datetime("ns"), "Src IP": pl.Utf8, "Dst IP": pl.Utf8, "Src Port": pl.Int64, "Dst Port": pl.Int64, "Size": pl.Int64, "TP": pl.Utf8})
    return pl.DataFrame(packets).with_columns(pl.from_epoch("Time", time_unit="ns").alias("Time"))


def normalize_direction(df: pl.DataFrame) -> pl.DataFrame:
    src_parts = pl.col("Src IP").str.split_exact(".", 3).struct
    dst_parts = pl.col("Dst IP").str.split_exact(".", 3).struct
    src_ip_enc = (
        src_parts.field("field_0").cast(pl.Int64) * 1_000_000_000
        + src_parts.field("field_1").cast(pl.Int64) * 1_000_000
        + src_parts.field("field_2").cast(pl.Int64) * 1_000
        + src_parts.field("field_3").cast(pl.Int64)
    )
    dst_ip_enc = (
        dst_parts.field("field_0").cast(pl.Int64) * 1_000_000_000
        + dst_parts.field("field_1").cast(pl.Int64) * 1_000_000
        + dst_parts.field("field_2").cast(pl.Int64) * 1_000
        + dst_parts.field("field_3").cast(pl.Int64)
    )
    out = df.with_columns(
        src_ip_enc.alias("Src IP enc"),
        dst_ip_enc.alias("Dst IP enc"),
    )
    source_greater = pl.col("Src IP enc") > pl.col("Dst IP enc")
    out = out.with_columns(
        pl.when(source_greater).then(pl.col("Src IP")).otherwise(pl.col("Dst IP")).alias("IP 1"),
        pl.when(source_greater).then(pl.col("Src Port")).otherwise(pl.col("Dst Port")).alias("Port 1"),
        pl.when(source_greater).then(pl.col("Dst IP")).otherwise(pl.col("Src IP")).alias("IP 2"),
        pl.when(source_greater).then(pl.col("Dst Port")).otherwise(pl.col("Src Port")).alias("Port 2"),
    )
    return out.drop(["Src IP enc", "Dst IP enc"])


def generate_flows(pkts: pl.DataFrame, timeout_seconds: int) -> pl.DataFrame:
    flow_keys = ["IP 1", "Port 1", "IP 2", "Port 2"]
    timeout_ns = timeout_seconds * 1_000_000_000

    group_map = pkts.select(flow_keys).unique(maintain_order=True).with_row_index("Group ID")
    out = (
        pkts.sort(flow_keys + ["Time"])
        .join(group_map, on=flow_keys, how="left")
        .with_columns(
            pl.col("Time").diff().over(flow_keys).alias("_gap"),
            pl.col("Time").cum_count().over(flow_keys).alias("_row_num"),
        )
        .with_columns(
            pl.col("_gap").dt.total_nanoseconds().fill_null(0).alias("_gap_ns"),
            ((pl.col("_row_num") == 1) | (pl.col("_gap").dt.total_nanoseconds().fill_null(0) >= timeout_ns)).alias("_new_flow"),
        )
        .with_columns(
            (pl.col("_new_flow").cast(pl.Int64).cum_sum().over(flow_keys) - 1).alias("Flow ID"),
            pl.duration(nanoseconds=pl.col("_gap_ns")).alias("Gap"),
        )
        .drop(["_gap", "_row_num", "_gap_ns", "_new_flow"])
    )

    out = out.with_columns(
        pl.when(
            (pl.col("Src IP") == pl.col("Src IP").first().over(["Group ID", "Flow ID"]))
            & (pl.col("Dst IP") == pl.col("Dst IP").first().over(["Group ID", "Flow ID"]))
            & (pl.col("Src Port") == pl.col("Src Port").first().over(["Group ID", "Flow ID"]))
            & (pl.col("Dst Port") == pl.col("Dst Port").first().over(["Group ID", "Flow ID"]))
        )
        .then(pl.lit(1))
        .otherwise(pl.lit(-1))
        .alias("Dir")
    )
    return out


def label_flows(flows: pl.DataFrame) -> pl.DataFrame:
    # CIC-IDS2017 attack schedules from the original ISCX/CN-TU labeling scripts
    # are applied with +3 hours relative to these parquet packet timestamps.
    # Keep override support for reproducibility checks.
    label_time_offset_hours = int(os.getenv("CIC_LABEL_TIME_OFFSET_HOURS", "3"))

    base_flows = flows.drop([c for c in ["Label", "Sublabel"] if c in flows.columns])

    flow_first = (
        base_flows.sort(["Group ID", "Flow ID", "Time"])
        .group_by(["Group ID", "Flow ID"])
        .agg(
            pl.first("Src IP").alias("Flow Src IP"),
            pl.first("Dst IP").alias("Flow Dst IP"),
            pl.min("Time").alias("Flow Start Time"),
            pl.max("Time").alias("Flow End Time"),
        )
    )

    flow_labels = flow_first.with_columns(
        pl.lit("Normal").alias("Label"),
        pl.lit("Normal").alias("Sublabel"),
    )
    for rule in LABEL_MAPS:
        start_time = rule["start_time"] + timedelta(hours=label_time_offset_hours)
        end_time = rule["end_time"] + timedelta(hours=label_time_offset_hours)
        if rule["victim"] is None:
            endpoint_cond = (pl.col("Flow Src IP") == rule["attacker"]) | (pl.col("Flow Dst IP") == rule["attacker"])
        else:
            endpoint_cond = (
                ((pl.col("Flow Src IP") == rule["attacker"]) & (pl.col("Flow Dst IP") == rule["victim"]))
                | ((pl.col("Flow Src IP") == rule["victim"]) & (pl.col("Flow Dst IP") == rule["attacker"]))
            )
        time_overlap_cond = (pl.col("Flow End Time") >= pl.lit(start_time)) & (pl.col("Flow Start Time") <= pl.lit(end_time))
        cond = endpoint_cond & time_overlap_cond
        flow_labels = flow_labels.with_columns(
            pl.when(cond).then(pl.lit(rule["label"])).otherwise(pl.col("Label")).alias("Label"),
            pl.when(cond).then(pl.lit(rule["sublabel"])).otherwise(pl.col("Sublabel")).alias("Sublabel"),
        )

    flow_labels = flow_labels.select(["Group ID", "Flow ID", "Label", "Sublabel"])
    return base_flows.join(flow_labels, on=["Group ID", "Flow ID"], how="left")


class LogGapEncoder:
    def __init__(self, min_digit: int = 3, base: int = 10, sub_units: int = 1, symbols: str = "@#$%^&*()_-+=?|\\{}[]<>~/!") -> None:
        if len(symbols) < base:
            raise ValueError("Not enough symbols for selected base.")
        self.min_digit = min_digit
        self.base = base
        self.sub_units = sub_units
        self.symbols = symbols[:base]

    def encode(self, value: int) -> str:
        scaled = int(max(value, 0) / self.sub_units)
        digits = []
        if scaled == 0:
            digits = [0]
        else:
            while scaled > 0:
                digits.append(scaled % self.base)
                scaled //= self.base
        encoded = "".join(self.symbols[d] for d in digits[::-1])
        if len(encoded) < self.min_digit:
            encoded = self.symbols[0] * (self.min_digit - len(encoded)) + encoded
        return encoded


def _digitize_with_edges(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    bins = np.searchsorted(edges, values, side="right") - 1
    return np.clip(bins, 0, len(edges) - 2)


def quantile_gap_encoder(gap_ms: np.ndarray, n_bins: int = 10) -> list[str]:
    values = np.nan_to_num(gap_ms, nan=0.0)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    binned = _digitize_with_edges(values, edges)
    symbols = "0123456789abcdefghijklmnopqrstuvwxyz"
    return [symbols[x] for x in binned]


def construct_sentences(flows_df: pl.DataFrame) -> pl.DataFrame:
    with_pairs = flows_df.sort(["Group ID", "Flow ID", "Time"]).with_columns(
        pl.concat_str([pl.col("Gap [enc b10 m3]"), pl.col("Size [enc log2]")], separator="").alias("_pair_b10m3_log2"),
        pl.concat_str([pl.col("Gap [enc b2 m1]"), pl.col("Size [enc log2]")], separator="").alias("_pair_b2m1_log2"),
        pl.concat_str([pl.col("Gap [enc b10 m1 s3]"), pl.col("Size [enc log2]")], separator="").alias("_pair_b10m1s3_log2"),
        pl.concat_str([pl.col("Gap [enc b10 m1]"), pl.col("Size [enc log2]")], separator="").alias("_pair_b10m1_log2"),
        pl.concat_str([pl.col("Gap [enc b10 m1]"), pl.col("Size [enc unif]")], separator="").alias("_pair_b10m1_unif"),
        pl.concat_str([pl.col("Gap [enc quantile10]"), pl.col("Size [enc log2]")], separator="").alias("_pair_q10_log2"),
    )

    grouped = with_pairs.group_by(["Flow ID", "Group ID"], maintain_order=True).agg(
        pl.col("Size"),
        pl.col("Gap [ms]"),
        pl.col("Size [log2]"),
        pl.col("Gap [log10 ms]"),
        pl.col("Dir"),
        pl.col("_pair_b10m3_log2").str.join("").alias("Sent [Size [enc log2] Gap [enc b2 m3]]"),
        pl.col("_pair_b2m1_log2").str.join("").alias("Sent [Size [enc log2] Gap [enc b2 m1]]"),
        pl.col("_pair_b10m1s3_log2").str.join("").alias("Sent [Size [enc log2] Gap [enc b10 m1 s3]]"),
        pl.col("_pair_b10m1_log2").str.join("").alias("Sent [Size [enc log2] Gap [enc b10 m1]]"),
        pl.col("_pair_b10m1_unif").str.join("").alias("Sent [Size [enc unif] Gap [enc b10 m1]]"),
        pl.col("_pair_q10_log2").str.join("").alias("Sent [Size [enc log2] Gap [enc quantile10]]"),
        pl.first("Label").alias("Label"),
        pl.first("Sublabel").alias("Sublabel"),
        pl.first("Time").alias("Time"),
    )

    return grouped.select(
        pl.col("Size"),
        pl.col("Gap [ms]"),
        pl.col("Size [log2]"),
        pl.col("Gap [log10 ms]"),
        pl.col("Dir").alias("Directions"),
        pl.col("Sent [Size [enc log2] Gap [enc b2 m3]]"),
        pl.col("Sent [Size [enc log2] Gap [enc b2 m1]]"),
        pl.col("Sent [Size [enc log2] Gap [enc b10 m1 s3]]"),
        pl.col("Sent [Size [enc log2] Gap [enc b10 m1]]"),
        pl.col("Sent [Size [enc unif] Gap [enc b10 m1]]"),
        pl.col("Sent [Size [enc log2] Gap [enc quantile10]]"),
        pl.col("Label"),
        pl.col("Sublabel"),
        pl.col("Time"),
    )


def construct_timeseries(flows_df: pl.DataFrame) -> pl.DataFrame:
    """
    Build per-flow 3D time-series reference representation.
    Per packet dimensions:
      1) gap in ms after previous packet
      2) packet size
      3) packet direction (1 / -1)
    """
    grouped = flows_df.sort(["Group ID", "Flow ID", "Time"]).group_by(["Flow ID", "Group ID"], maintain_order=True).agg(
        pl.col("Gap [ms]").alias("ts_gap_ms"),
        pl.col("Size").alias("ts_size"),
        pl.col("Dir").alias("ts_dir"),
        pl.len().alias("seq_len"),
        pl.first("Label").alias("Label"),
        pl.first("Sublabel").alias("Sublabel"),
        pl.first("Time").alias("Time"),
    )
    return grouped.select(
        pl.col("ts_gap_ms"),
        pl.col("ts_size"),
        pl.col("ts_dir"),
        pl.col("seq_len"),
        pl.col("Label"),
        pl.col("Sublabel"),
        pl.col("Time"),
    )


def encode_features(labeled: pl.DataFrame) -> pl.DataFrame:
    gap_ms = labeled.select((pl.col("Gap").dt.total_microseconds().cast(pl.Float64) / 1000.0).alias("Gap [ms]")).to_series().to_numpy()
    size_np = labeled.get_column("Size").to_numpy()
    dir_np = labeled.get_column("Dir").to_numpy()
    size_log2 = np.log2(size_np + 1.0)
    gap_log10 = np.log10(gap_ms + 0.001)

    lge_b2 = LogGapEncoder(min_digit=1, base=2)
    gap_b2_m1 = [lge_b2.encode(int(x)) for x in np.nan_to_num(gap_ms, nan=0.0)]
    gap_quantile10 = quantile_gap_encoder(gap_ms, n_bins=10)

    n_bins = 26
    size_min = float(np.min(size_np))
    size_max = float(np.max(size_np))
    if size_max == size_min:
        size_unif_bin = np.zeros_like(size_np, dtype=int)
    else:
        size_unif_bin = np.floor((size_np - size_min) / (size_max - size_min) * n_bins).astype(int)
        size_unif_bin = np.clip(size_unif_bin, 0, n_bins - 1)

    log2_edges = np.concatenate([np.zeros(1), np.arange(1, 14, 0.5)])
    log2_edges[0] = -np.inf
    log2_edges[-1] = np.inf
    size_log2_bin = _digitize_with_edges(size_log2, log2_edges)

    up = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), dtype="<U1")
    lo = np.array(list("abcdefghijklmnopqrstuvwxyz"), dtype="<U1")
    size_enc_log2 = np.where(dir_np == 1, up[size_log2_bin], lo[size_log2_bin]).tolist()
    size_enc_unif = np.where(dir_np == 1, up[size_unif_bin], lo[size_unif_bin]).tolist()

    out = labeled.with_columns(
        pl.Series("Gap [ms]", gap_ms),
        pl.Series("Gap [log10 ms]", gap_log10),
        pl.Series("Size [log2]", size_log2),
        pl.Series("Gap [enc b2 m1]", gap_b2_m1),
        pl.Series("Gap [enc quantile10]", gap_quantile10),
        pl.Series("Size [unif bin]", size_unif_bin),
        pl.Series("Size [log2 bin]", size_log2_bin),
        pl.Series("Size [enc log2]", size_enc_log2),
        pl.Series("Size [enc unif]", size_enc_unif),
    )
    # base-10 symbol encodings are vectorized in polars string ops
    digit_map = {
        "0": "@",
        "1": "#",
        "2": "$",
        "3": "%",
        "4": "^",
        "5": "&",
        "6": "*",
        "7": "(",
        "8": ")",
        "9": "_",
    }

    def _to_symbol_expr(expr: pl.Expr, pad_to: int) -> pl.Expr:
        s = expr.cast(pl.Utf8).str.pad_start(pad_to, "0")
        for d, sym in digit_map.items():
            s = s.str.replace_all(d, sym)
        return s

    int_gap_ms = pl.col("Gap [ms]").fill_nan(0.0).fill_null(0.0).floor().cast(pl.Int64)
    return out.with_columns(
        _to_symbol_expr(int_gap_ms, 3).alias("Gap [enc b10 m3]"),
        _to_symbol_expr((int_gap_ms // 3), 1).alias("Gap [enc b10 m1 s3]"),
        _to_symbol_expr(int_gap_ms, 1).alias("Gap [enc b10 m1]"),
    )


def _stamp_path(day: str) -> Path:
    return PREPROCESSED_DIR / "stamps" / f"{day}.json"


def _stamp(timeout_seconds: int) -> dict:
    return {"label_rules": label_rules_fingerprint(), "timeout_seconds": int(timeout_seconds)}


def _day_outputs_exist(day: str, timeout_seconds: int = 3) -> bool:
    """All outputs exist and were produced with the current labelling rules and flow timeout."""
    try:
        stamp = json.loads(_stamp_path(day).read_text(encoding="utf-8"))
    except Exception:
        return False
    if stamp != _stamp(timeout_seconds):
        return False
    day_path = Path(day).with_suffix(".parquet")
    required = [
        PREPROCESSED_DIR / "packets" / day_path,
        PREPROCESSED_DIR / "flows" / day_path,
        PREPROCESSED_DIR / "labels" / day_path,
        PREPROCESSED_DIR / "sentences" / day_path,
        PREPROCESSED_DIR / "timeseries" / day_path,
    ]
    return all(path.exists() for path in required)


def preprocess_day(day: str, from_pcap: bool, timeout_seconds: int, skip_existing: bool) -> bool:
    if skip_existing and _day_outputs_exist(day, timeout_seconds):
        print(f"[SKIP] {day} already has packets/flows/labels/sentences/timeseries artifacts (current labelling rules).")
        return False

    packets_dir = PREPROCESSED_DIR / "packets"
    flows_dir = PREPROCESSED_DIR / "flows"
    labels_dir = PREPROCESSED_DIR / "labels"
    sentences_dir = PREPROCESSED_DIR / "sentences"
    timeseries_dir = PREPROCESSED_DIR / "timeseries"
    for folder in [packets_dir, flows_dir, labels_dir, sentences_dir, timeseries_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    day_path = Path(day).with_suffix(".parquet")
    if from_pcap:
        packets = read_pcap((RAW_DIR / "PCAPs" / day).with_suffix(".pcap"))
        packets = normalize_direction(packets)
        packets.write_parquet(packets_dir / day_path)
    else:
        packets = pl.read_parquet(packets_dir / day_path)
        if "IP 1" not in packets.columns:
            packets = normalize_direction(packets)
            packets.write_parquet(packets_dir / day_path)

    tcp_packets = packets.filter(pl.col("TP") == "TCP")
    flows = generate_flows(tcp_packets, timeout_seconds=timeout_seconds)
    flows.write_parquet(flows_dir / day_path)

    labeled = label_flows(flows)
    labeled.write_parquet(labels_dir / day_path)

    encoded = encode_features(labeled)
    encoded.write_parquet(flows_dir / day_path)

    timeseries = construct_timeseries(encoded)
    timeseries.write_parquet(timeseries_dir / day_path)

    sentences = construct_sentences(encoded)
    sentences.write_parquet(sentences_dir / day_path)
    _stamp_path(day).parent.mkdir(parents=True, exist_ok=True)
    _stamp_path(day).write_text(json.dumps(_stamp(timeout_seconds)), encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CIC-IDS-2017 into flow2sentence datasets (Polars implementation).")
    parser.add_argument("--days", nargs="+", default=CIC_DAYS, help="Days to process.")
    parser.add_argument("--from-pcap", action="store_true", help="Recompute packet parquet files from raw pcap.")
    parser.add_argument("--timeout-seconds", type=int, default=3, help="Flow timeout in seconds.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip a day when all expected output artifacts already exist.")
    parser.add_argument("--seed", type=int, default=9)
    args = parser.parse_args()

    seed_everything(args.seed)
    for day in args.days:
        print(f"--- Processing {day} ---")
        preprocess_day(day=day, from_pcap=args.from_pcap, timeout_seconds=args.timeout_seconds, skip_existing=bool(args.skip_existing))


if __name__ == "__main__":
    main()
