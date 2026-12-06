"""Query Google Scholar result pages and print title, venue line and snippet (first page, 10 results)."""
import html
import re
import sys
import time
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

QUERIES = [
    ('D1', '"cross-dataset" intrusion detection "packet sizes" "inter-arrival" sequence model generalization'),
    ('D1', 'cross-dataset generalization intrusion detection packet-level sequence LSTM transformer CIC-IDS2017 UNSW-NB15 raw packets'),
    ('D1', '"MAWI" false alarm rate supervised intrusion detection trained on CIC-IDS2017'),
    ('D1', 'nPrint OR "FS-Net" cross-dataset intrusion detection domain shift packet sequence'),
    ('D2', '"leave-one-attack-out" OR "leave one attack out" intrusion detection deep learning unknown attacks'),
    ('D2', 'energy score Mahalanobis out-of-distribution network intrusion detection benchmark unknown attacks'),
    ('D3', 'self-supervised pretraining packet length inter-arrival time direction sequences intrusion detection few-shot'),
    ('D3', 'MAWI pretraining traffic foundation model metadata packet sizes timing transfer'),
    ('D4', 'adversarial packet padding timing delay evasion sequence model versus flow features intrusion detection comparison'),
    ('D5', 'automata extraction OR regular expression extraction recurrent neural network network traffic signatures intrusion'),
    ('LN', 'CIC-IDS2017 label noise attacker traffic outside attack windows false positives'),
    ('REP', 'flow2sentence OR "traffic transcription" OR "network flows as sentences" LSTM intrusion detection'),
]


def fetch(q: str) -> str:
    url = "https://scholar.google.com/scholar?" + urllib.parse.urlencode({"q": q, "hl": "en", "as_ylo": "2018"})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", errors="replace")


def strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def parse(page: str):
    for block in re.findall(r'<div class="gs_ri">(.*?)</div></div>', page, flags=re.S):
        title = re.search(r'<h3 class="gs_rt"[^>]*>(.*?)</h3>', block, flags=re.S)
        meta = re.search(r'<div class="gs_a"[^>]*>(.*?)</div>', block, flags=re.S)
        snip = re.search(r'<div class="gs_rs"[^>]*>(.*?)</div>', block, flags=re.S)
        cited = re.search(r'>Cited by (\d+)<', block)
        yield (strip(title.group(1)) if title else "?", strip(meta.group(1)) if meta else "",
               strip(snip.group(1))[:300] if snip else "", cited.group(1) if cited else "0")


def main(out: str) -> None:
    lines = []
    for tag, q in QUERIES:
        try:
            page = fetch(q)
        except Exception as e:  # noqa: BLE001
            lines.append(f"\n## [{tag}] {q}\nERROR {e}")
            continue
        if "gs_captcha" in page or "unusual traffic" in page:
            lines.append(f"\n## [{tag}] {q}\nBLOCKED (captcha)")
            break
        lines.append(f"\n## [{tag}] {q}")
        for t, m, s, c in parse(page):
            lines.append(f"- [{c}] {t} | {m}\n  {s}")
        time.sleep(8)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("done", out)


if __name__ == "__main__":
    main(sys.argv[1])
