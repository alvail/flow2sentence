from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PREPROCESSED_DIR = DATA_DIR / "preprocessed" / "CIC-IDS-2017"
RAW_DIR = DATA_DIR / "raw" / "CIC-IDS-2017"


def project_relative(path: str | Path) -> str:
    """Path relative to the project root (POSIX style); paths outside the project are returned unchanged."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve_project_path(path: str | Path) -> Path:
    """Inverse of project_relative: relative paths are resolved against the project root."""
    return PROJECT_ROOT / path


def with_portable_output_dir(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of a run table whose ``output_dir`` is project-relative, so published tables carry no machine paths."""
    if "output_dir" not in df.columns:
        return df
    return df.assign(output_dir=df["output_dir"].map(project_relative))

CIC_DAYS = [
    "Monday-WorkingHours",
    "Tuesday-WorkingHours",
    "Wednesday-WorkingHours",
    "Thursday-WorkingHours",
    "Friday-WorkingHours",
]

LABEL_MAPS = [
    {"start_time": pd.to_datetime("2017-07-04 09:20:00"), "end_time": pd.to_datetime("2017-07-04 10:20:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "Brute Force", "sublabel": "FTP-Patator"},
    {"start_time": pd.to_datetime("2017-07-04 14:00:00"), "end_time": pd.to_datetime("2017-07-04 15:00:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "Brute Force", "sublabel": "SSH-Patator"},
    {"start_time": pd.to_datetime("2017-07-05 09:47:00"), "end_time": pd.to_datetime("2017-07-05 10:10:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "DoS / DDoS", "sublabel": "DoS slowloris"},
    {"start_time": pd.to_datetime("2017-07-05 10:14:00"), "end_time": pd.to_datetime("2017-07-05 10:35:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "DoS / DDoS", "sublabel": "DoS Slowhttptest"},
    {"start_time": pd.to_datetime("2017-07-05 10:43:00"), "end_time": pd.to_datetime("2017-07-05 11:00:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "DoS / DDoS", "sublabel": "DoS Hulk"},
    {"start_time": pd.to_datetime("2017-07-05 11:10:00"), "end_time": pd.to_datetime("2017-07-05 11:23:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "DoS / DDoS", "sublabel": "DoS GoldenEye"},
    {"start_time": pd.to_datetime("2017-07-05 15:12:00"), "end_time": pd.to_datetime("2017-07-05 15:32:00"), "attacker": "172.16.0.1", "victim": "192.168.10.51", "label": "DoS / DDoS", "sublabel": "Heartbleed"},
    {"start_time": pd.to_datetime("2017-07-06 09:20:00"), "end_time": pd.to_datetime("2017-07-06 10:00:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "Web Attack", "sublabel": "Brute Force"},
    {"start_time": pd.to_datetime("2017-07-06 10:15:00"), "end_time": pd.to_datetime("2017-07-06 10:35:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "Web Attack", "sublabel": "XSS"},
    {"start_time": pd.to_datetime("2017-07-06 10:40:00"), "end_time": pd.to_datetime("2017-07-06 10:42:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "Web Attack", "sublabel": "Sql Injection"},
    {"start_time": pd.to_datetime("2017-07-06 14:17:00"), "end_time": pd.to_datetime("2017-07-06 14:37:00"), "attacker": "172.16.0.1", "victim": "192.168.10.8", "label": "Infiltration", "sublabel": "Dropbox download"},
    {"start_time": pd.to_datetime("2017-07-06 14:51:00"), "end_time": pd.to_datetime("2017-07-06 15:05:00"), "attacker": "205.174.165.73", "victim": "192.168.10.25", "label": "Infiltration", "sublabel": "Cool disk"},
    {"start_time": pd.to_datetime("2017-07-06 15:02:00"), "end_time": pd.to_datetime("2017-07-06 15:47:00"), "attacker": "192.168.10.8", "victim": None, "label": "Infiltration", "sublabel": "Dropbox download (Portscan + Nmap)"},
    {"start_time": pd.to_datetime("2017-07-07 10:00:00"), "end_time": pd.to_datetime("2017-07-07 11:04:00"), "attacker": "205.174.165.73", "victim": None, "label": "Botnet", "sublabel": "ARES"},
    {"start_time": pd.to_datetime("2017-07-07 13:53:00"), "end_time": pd.to_datetime("2017-07-07 14:37:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "PortScan", "sublabel": "PortScan - Firewall on"},
    {"start_time": pd.to_datetime("2017-07-07 14:49:00"), "end_time": pd.to_datetime("2017-07-07 15:31:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "PortScan", "sublabel": "PortScan - Firewall off"},
    {"start_time": pd.to_datetime("2017-07-07 15:54:00"), "end_time": pd.to_datetime("2017-07-07 16:18:00"), "attacker": "172.16.0.1", "victim": "192.168.10.50", "label": "DoS / DDoS", "sublabel": "LOIT"},
]


def label_rules_fingerprint() -> str:
    """Hash of the labelling rules; preprocessing outputs are recomputed when the rules change."""
    import hashlib

    text = repr([(str(r["start_time"]), str(r["end_time"]), r["attacker"], r["victim"], r["label"], r["sublabel"]) for r in LABEL_MAPS])
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def seed_everything(seed: int = 9) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
