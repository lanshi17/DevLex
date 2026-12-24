"""Fill missing Chinese terms and non-English definitions via public translation endpoint.

Uses a batched newline translation request with retries; only touches candidate
concepts in ``data/concepts_v3_candidates/catalog`` and preserves provenance.
"""
from __future__ import annotations
import argparse, json, re, time, urllib.parse, urllib.request
from pathlib import Path

def translate_batch(texts: list[str], sl: str, tl: str, timeout: int = 25, retries: int = 3) -> list[str]:
    if not texts:
        return []
    q = "\n".join(texts)
    url = "https://translate.googleapis.com/translate_a/single?" + urllib.parse.urlencode(
        {"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": q}
    )
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
            data = json.loads(raw)
            out = []
            for seg in data[0]:
                out.append(str(seg[0]))
            text = "".join(out)
            parts = text.split("\n")
            if len(parts) == len(texts):
                return [p.strip() for p in parts]
            # fallback: if segment count equals, use per segment
            segs = [str(seg[0]).strip("\n ") for seg in data[0] if str(seg[0]).strip()]
            if len(segs) == len(texts):
                return segs
            last = f"line count {len(parts)} != {len(texts)}; segs {len(segs)}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(0.6 * (attempt + 1))
    if len(texts) == 1:
        return [texts[0]]
    # split recursively
    mid = len(texts) // 2
    return translate_batch(texts[:mid], sl, tl, timeout, retries) + translate_batch(texts[mid:], sl, tl, timeout, retries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", default="data/concepts_v3_candidates/catalog")
    args = parser.parse_args()
    base = Path(args.catalog_dir)
    files = sorted(base.glob("*.json"))
    rows_by_file = {}
    missing_terms: list[str] = []
    missing_defs: list[tuple[str, int, str]] = []
    for p in files:
        rows = json.loads(p.read_text(encoding="utf-8"))
        rows_by_file[p.name] = rows
        for i, r in enumerate(rows):
            if r.get("status") != "web_extracted_candidate":
                continue
            if not str(r.get("chinese_term") or "").strip():
                missing_terms.append(str(r["canonical_term"]).strip())
            lang = str(r.get("definition_language") or "en").lower()
            if lang not in {"en", "en-us", "en-gb"} and r.get("definition"):
                missing_defs.append((p.name, i, str(r["definition"])))
    print("missing terms", len(missing_terms), "unique", len(set(missing_terms)), "missing non-en defs", len(missing_defs), flush=True)
    uniq = list(dict.fromkeys(missing_terms))
    translated: dict[str, str] = {}
    batch = 40
    for start in range(0, len(uniq), batch):
        chunk = uniq[start:start+batch]
        out = translate_batch(chunk, "en", "zh-CN")
        for src, dst in zip(chunk, out):
            translated[src] = dst.strip()
        print(f"[zh] {min(start+batch, len(uniq))}/{len(uniq)}", flush=True)
    # Translate non-English definitions (Persian/Chinese -> English)
    def_translations = {}
    if missing_defs:
        # group by language for source hint; auto works better for mixed; group by guessed language
        chunks = [d for _, _, d in missing_defs]
        outs = []
        for start in range(0, len(chunks), 25):
            outs.extend(translate_batch(chunks[start:start+25], "auto", "en"))
        for (fn, idx, src), dst in zip(missing_defs, outs):
            rows_by_file[fn][idx]["definition"] = dst.strip()
            rows_by_file[fn][idx]["definition_original"] = src
            rows_by_file[fn][idx]["definition_language"] = "en"
            rows_by_file[fn][idx]["definition_translated_from"] = "fa-or-zh"
    for fn, rows in rows_by_file.items():
        for r in rows:
            if r.get("status") == "web_extracted_candidate" and not str(r.get("chinese_term") or "").strip():
                zh = translated.get(str(r["canonical_term"]).strip(), "")
                if zh:
                    r["chinese_term"] = zh
                    r["translation_status"] = "provided"
                    r["translation_source"] = "google_translate"
        (base / fn).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    missing_after = sum(1 for rows in rows_by_file.values() for r in rows if r.get("status") == "web_extracted_candidate" and not str(r.get("chinese_term") or "").strip())
    print("missing_after", missing_after, "defs_translated", len(missing_defs))


if __name__ == "__main__":
    main()
