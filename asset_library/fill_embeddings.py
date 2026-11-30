#!/usr/bin/env python3
"""B) Fill the `embedding` column of catalog_v2 for semantic retrieval.

The catalog ships with FTS5 keyword search only; the embedding column was left
NULL. This fills it with BAAI/bge-m3 (1024-d, multilingual) served by the
INTERNAL router — the external proxy's OpenAI embedding models are dead
(upstream DNS failure), so `text-embedding-3-small` (the agents repo default)
cannot be used.

Embeds a retrieval text built from caption + name + pack + visual_elements, and
skips assets that are useless for retrieval (placeholders, uninformative
captions) unless --all is given.
"""
from __future__ import annotations
import argparse, array, json, os, sqlite3, sys, threading, time
import requests
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("PRPRODUCER_EMBEDDING_BASE_URL", "http://127.0.0.1:9200/v1")
MODEL = "eval-BAAI-bge-m3-embedding"
DIM = 1024

def load_key():
    k = (os.environ.get("API_KEY") or os.environ.get("PRPRODUCER_API_KEY"))
    if not k:
        raise RuntimeError("Set API_KEY or PRPRODUCER_API_KEY to your model-endpoint key")
    return k.strip()

def retrieval_text(r):
    """What we actually want to match a query against."""
    parts = [r["caption"] or ""]
    if r["name"]:
        parts.append(os.path.splitext(r["name"])[0].replace("_", " ").replace("-", " "))
    if r["pack_name"]:
        parts.append(r["pack_name"].replace("_", " "))
    try:
        ve = json.loads(r["visual_elements"] or "[]")
        if ve: parts.append("; ".join(ve[:6]))
    except Exception:
        pass
    return " | ".join(p for p in parts if p)[:2000]

TOK = {"n": 0}
_lk = threading.Lock()

def embed(texts, key, retries=4):
    s = requests.Session(); s.trust_env = False
    for a in range(retries):
        try:
            r = s.post(f"{BASE}/embeddings", headers={"Authorization": f"Bearer {key}"},
                       json={"model": MODEL, "input": texts}, timeout=120)
            if r.status_code in (429, 502, 503):
                time.sleep(2 + 2 * a); continue
            if r.status_code != 200:
                time.sleep(1 + a); continue
            j = r.json()
            with _lk:
                TOK["n"] += (j.get("usage") or {}).get("total_tokens", 0)
            out = [None] * len(texts)
            for d in j["data"]:
                out[d.get("index", 0)] = d["embedding"]
            if any(v is None for v in out): continue
            return out
        except Exception:
            time.sleep(1 + 2 * a)
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="also embed placeholders/uninformative")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    key = load_key()
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("PRAGMA table_info(assets)")}
    if "embedding_dim" not in cols:
        con.execute("ALTER TABLE assets ADD COLUMN embedding_dim INT")

    where = "embedding IS NULL"
    if not args.all:
        where += " AND is_placeholder=0 AND caption_uninformative=0 AND caption != ''"
    q = f"SELECT sha256,name,pack_name,caption,visual_elements FROM assets WHERE {where}"
    if args.limit: q += f" LIMIT {args.limit}"
    rows = con.execute(q).fetchall()
    print(f"to embed: {len(rows)} assets (model={MODEL}, dim={DIM})", flush=True)
    if not rows: return

    items = [(r["sha256"], retrieval_text(r)) for r in rows]
    batches = [items[i:i+args.batch] for i in range(0, len(items), args.batch)]
    results = {}
    done = [0]; t0 = time.time()
    def work(b):
        vecs = embed([t for _, t in b], key)
        if vecs:
            with _lk:
                for (sha, _), v in zip(b, vecs):
                    results[sha] = v
        with _lk:
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == len(batches):
                el = time.time() - t0
                eta = (len(batches) - done[0]) / max(done[0] / max(el, 1e-9), 1e-9) / 60
                sys.stdout.write(f"\r  {done[0]}/{len(batches)} batches, {len(results)} vecs, "
                                 f"{el/60:.1f}min, ETA {eta:.1f}min")
                sys.stdout.flush()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(work, batches))
    print(f"\nembedded {len(results)}/{len(items)} in {(time.time()-t0)/60:.1f} min, "
          f"{TOK['n']:,} tokens")

    print("writing vectors...", flush=True)
    for sha, v in results.items():
        con.execute("UPDATE assets SET embedding=?, embedding_model=?, embedding_dim=? WHERE sha256=?",
                    (sqlite3.Binary(array.array("f", v).tobytes()), MODEL, len(v), sha))
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM assets WHERE embedding IS NOT NULL").fetchone()[0]
    print(f"done. rows with embedding: {n}")
    con.close()

if __name__ == "__main__":
    main()
