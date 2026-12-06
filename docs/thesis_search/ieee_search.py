"""Query IEEE Xplore's public search endpoint for the thesis novelty check; writes a markdown digest."""
import json
import sys
import time
import urllib.request

QUERIES = {
    "D1 cross-dataset packet sequence": [
        '"cross-dataset" AND "intrusion detection" AND ("packet sequence" OR "packet length" OR "inter-arrival")',
        '"cross-dataset" AND "intrusion detection" AND (LSTM OR transformer)',
        '"generalization" AND "intrusion detection" AND "CIC-IDS2017" AND ("UNSW-NB15" OR "CSE-CIC-IDS2018")',
        '"domain shift" AND "network intrusion detection" AND (packet OR sequence)',
        '"MAWI" AND ("intrusion detection" OR "false positive" OR "false alarm") AND (supervised OR "deep learning")',
        '"encrypted traffic" AND "intrusion detection" AND "packet length" AND "cross-dataset"',
    ],
    "D2 open-set zero-day": [
        '"open set" AND "intrusion detection" AND ("deep learning" OR LSTM OR transformer)',
        '"zero-day" AND "intrusion detection" AND ("leave-one" OR "unseen attack") AND "CIC-IDS2017"',
        '("out-of-distribution" OR "energy score" OR Mahalanobis) AND "network intrusion detection"',
    ],
    "D3 self-supervised pretraining": [
        '("self-supervised" OR "contrastive" OR "pre-training") AND "intrusion detection" AND ("packet length" OR "inter-arrival" OR metadata)',
        '"foundation model" AND ("network traffic" OR "encrypted traffic") AND ("intrusion detection" OR "few-shot")',
        '"masked" AND "pre-train" AND "network traffic" AND "packet" AND ("intrusion" OR "anomaly")',
    ],
    "D4 adversarial problem-space": [
        '"adversarial" AND "intrusion detection" AND ("packet padding" OR "packet injection" OR "timing") AND ("problem space" OR "traffic space" OR realistic)',
        '"adversarial" AND "network intrusion detection" AND (LSTM OR "sequence model" OR transformer) AND robustness',
    ],
    "D5 explanations to signatures": [
        '("rule extraction" OR "automata extraction" OR "signature generation") AND ("recurrent neural network" OR LSTM OR transformer) AND (intrusion OR "network traffic")',
        '("explainable" OR XAI) AND "intrusion detection" AND ("decision tree" OR rules OR signatures) AND (distillation OR surrogate)',
    ],
    "Label noise via false alarms": [
        '"label noise" AND "intrusion detection" AND ("CIC-IDS2017" OR CICIDS2017)',
        '("labeling errors" OR "mislabeled") AND "intrusion detection dataset"',
    ],
}

HEADERS = {
    "Origin": "https://ieeexplore.ieee.org",
    "Referer": "https://ieeexplore.ieee.org/search/searchresult.jsp",
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}


def search(q: str, rows: int = 25) -> dict:
    body = json.dumps({"queryText": q, "highlight": False, "returnType": "SEARCH", "matchPubs": True,
                       "rowsPerPage": rows, "pageNumber": 1, "ranges": ["2018_2026_Year"]}).encode()
    req = urllib.request.Request("https://ieeexplore.ieee.org/rest/search", data=body, headers=HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main(out: str) -> None:
    seen = set()
    lines = []
    for group, queries in QUERIES.items():
        lines.append(f"\n# {group}\n")
        for q in queries:
            try:
                res = search(q)
            except Exception as e:  # noqa: BLE001
                lines.append(f"\n## {q}\nERROR {e}\n")
                continue
            recs = res.get("records", [])
            lines.append(f"\n## {q}  (total {res.get('totalRecords', 0)})\n")
            for rec in recs:
                key = rec.get("doi") or rec.get("articleNumber")
                dup = " (dup)" if key in seen else ""
                seen.add(key)
                authors = ", ".join(a.get("preferredName", "") for a in rec.get("authors", [])[:4])
                abstract = (rec.get("abstract") or "").replace("\n", " ")
                lines.append(f"- {rec.get('publicationYear')} | **{rec.get('articleTitle')}** | {authors} | "
                             f"{rec.get('publicationTitle')} | doi:{rec.get('doi')} | cites:{rec.get('citationCount', '?')}{dup}")
                if not dup:
                    lines.append(f"  - {abstract[:600]}")
            time.sleep(1.5)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("written", out, "unique records:", len(seen))


if __name__ == "__main__":
    main(sys.argv[1])
