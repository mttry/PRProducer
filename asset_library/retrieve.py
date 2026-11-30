#!/usr/bin/env python3
"""Unified asset retriever for the VideoDesigner AssetCollector.

Consumes the `query` field emitted by concept extraction / sequence planning and
returns ranked assets. Two backends behind one interface:

  local  — catalog_v2.sqlite (local library): hybrid FTS5 keyword + bge-m3 vector,
           filtered by the 4-way class (semantic/effect/mask/audio) and style.
  stock  — Pixabay + Pexels (photos & videos) for real-world semantic footage
           that local library lacks.

Keys are read from the environment (see PRPRODUCER_STOCK_KEYS_FILE in configs/env.example); never
hardcode them.
"""
from __future__ import annotations
from prp_config import CATALOG_DB, EMBEDDING_BASE_URL, EMBEDDING_MODEL
import argparse, array, hashlib, json, math, os, sqlite3, threading, time
import numpy as np
import requests

EMB_BASE = EMBEDDING_BASE_URL
EMB_MODEL = EMBEDDING_MODEL
DEFAULT_DB = CATALOG_DB

# Cached, L2-normalised embedding matrix + parallel metadata arrays. A pure
# Python dot-product loop over 123k x 1024 floats took >90 s per query; one
# numpy matmul over the same data takes ~50 ms.
_IDX = None
_IDX_LOCK = threading.Lock()


def _cache_path(db):
    """Local-disk index cache. The catalog lives on a high-latency network FS, so
    reading 123k blobs out of it costs minutes; the npz reloads in under a second."""
    # hashlib, not hash(): str hashes are salted per process, so hash() gave every run its
    # own 525 MB copy and filled the /tmp tmpfs (18 stale copies on 10-26).
    digest = hashlib.md5(os.path.abspath(db).encode()).hexdigest()[:12]
    return os.path.join("/tmp", "asset_idx_" + digest + ".npz")


def _load_index(db, rebuild=False):
    """Load (and cache) the whole embedding matrix once. ~500 MB float32."""
    global _IDX
    with _IDX_LOCK:
        if _IDX is not None and _IDX["db"] == db and not rebuild:
            return _IDX
        cp = _cache_path(db)
        if os.path.exists(cp) and not rebuild and os.path.getmtime(cp) >= os.path.getmtime(db):
            z = np.load(cp, allow_pickle=False)
            _IDX = {"db": db, "M": z["M"], "sha": z["sha"], "aclass": z["aclass"],
                    "style": z["style"], "media": z["media"], "usable": z["usable"]}
            return _IDX
        con = sqlite3.connect(db)
        rows = con.execute("""SELECT sha256, aclass, style, media_type, is_placeholder,
            caption_uninformative, embedding FROM assets WHERE embedding IS NOT NULL""").fetchall()
        con.close()
        n = len(rows)
        M = np.empty((n, 1024), dtype=np.float32)
        sha = []; acl = []; sty = []; med = []; usable = np.empty(n, dtype=bool)
        for i, (s, ac, st, mt, ph, bad, blob) in enumerate(rows):
            M[i] = np.frombuffer(blob, dtype=np.float32, count=1024)
            sha.append(s); acl.append(ac or ""); sty.append(st or ""); med.append(mt or "")
            usable[i] = (not ph) and (not bad)
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        _IDX = {"db": db, "M": M, "sha": np.array(sha), "aclass": np.array(acl),
                "style": np.array(sty), "media": np.array(med), "usable": usable}
        try:
            np.savez(cp, M=M, sha=_IDX["sha"], aclass=_IDX["aclass"], style=_IDX["style"],
                     media=_IDX["media"], usable=usable)
        except Exception as e:
            print(f"  (index cache not written: {e})")
        return _IDX


def _session():
    s = requests.Session(); s.trust_env = False   # local proxy breaks TLS
    return s

def _proxy_key():
    k = (os.environ.get("API_KEY") or os.environ.get("PRPRODUCER_API_KEY"))
    if not k:
        raise RuntimeError("Set API_KEY or PRPRODUCER_API_KEY to your model-endpoint key")
    return k.strip()


# ---------------------------------------------------------------- local library
def embed_query(text):
    r = _session().post(f"{EMB_BASE}/embeddings",
        headers={"Authorization": f"Bearer {_proxy_key()}"},
        json={"model": EMB_MODEL, "input": [text]}, timeout=60)
    r.raise_for_status()
    return r.json()["data"][0]["embedding"]

def _fts_query(text):
    toks = [t for t in "".join(c if c.isalnum() or c.isspace() else " " for c in text).split() if len(t) > 1]
    return " OR ".join(toks) if toks else None

def search_local(db, query, aclass=None, style=None, media_type=None, top_k=10,
                 pool=300, alpha=0.6, exclude_unusable=True):
    """Hybrid search. alpha weights the vector score vs the keyword score."""
    con = sqlite3.connect(db); con.row_factory = sqlite3.Row
    filt = []
    params = []
    if aclass: filt.append("a.aclass = ?"); params.append(aclass)
    if style: filt.append("a.style = ?"); params.append(style)
    if media_type: filt.append("a.media_type = ?"); params.append(media_type)
    if exclude_unusable:
        filt.append("a.is_placeholder = 0 AND a.caption_uninformative = 0")
    where = (" AND " + " AND ".join(filt)) if filt else ""

    # 1) lexical candidates
    lex = {}
    mq = _fts_query(query)
    if mq:
        sql = (f"SELECT a.sha256, bm25(assets_fts) AS s FROM assets_fts "
               f"JOIN assets a ON a.sha256 = assets_fts.sha256 "
               f"WHERE assets_fts MATCH ?{where} ORDER BY s LIMIT ?")
        for r in con.execute(sql, [mq] + params + [pool]):
            lex[r["sha256"]] = -r["s"]          # bm25 is lower-is-better
    if lex:
        lo, hi = min(lex.values()), max(lex.values())
        rng = (hi - lo) or 1.0
        lex = {k: (v - lo) / rng for k, v in lex.items()}

    # 2) vector candidates — one numpy matmul over the cached matrix
    idx = _load_index(db)
    qv = np.asarray(embed_query(query), dtype=np.float32)
    qv /= (np.linalg.norm(qv) + 1e-9)
    mask = np.ones(len(idx["sha"]), dtype=bool)
    if aclass: mask &= (idx["aclass"] == aclass)
    if style: mask &= (idx["style"] == style)
    if media_type: mask &= (idx["media"] == media_type)
    if exclude_unusable: mask &= idx["usable"]
    sel = np.flatnonzero(mask)
    vec = {}
    if sel.size:
        scores = idx["M"][sel] @ qv
        k = min(pool, sel.size)
        top = sel[np.argpartition(-scores, k - 1)[:k]] if k < sel.size else sel
        for i in top:
            vec[str(idx["sha"][i])] = float(idx["M"][i] @ qv)

    # 3) fuse
    keys = set(lex) | set(vec)
    fused = {k: alpha * vec.get(k, 0.0) + (1 - alpha) * lex.get(k, 0.0) for k in keys}
    top = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    out = []
    for sha, score in top:
        r = con.execute("""SELECT sha256,name,aclass,style,media_type,duration_seconds,width,height,
            has_alpha,needs_chroma_key,mask_pair_of,pack_name,caption,source_path,
            audio_content_type,audio_mood FROM assets WHERE sha256=?""", (sha,)).fetchone()
        d = dict(r); d["score"] = round(score, 4)
        d["vec"] = round(vec.get(sha, 0.0), 4); d["lex"] = round(lex.get(sha, 0.0), 4)
        out.append(d)
    con.close()
    return out


# ------------------------------------------------------------------ stock sites
def _trim_query(q, limit=95):
    """Pixabay rejects queries over 100 chars with a 400. Planner prompts are far
    longer than that, so keep the leading words that fit."""
    q = " ".join((q or "").split())
    if len(q) <= limit:
        return q
    out = []
    n = 0
    for w in q.split():
        if n + len(w) + (1 if out else 0) > limit:
            break
        n += len(w) + (1 if out else 0)
        out.append(w)
    return " ".join(out) or q[:limit]


def search_pixabay(query, media="video", per_page=10, min_width=1920):
    key = os.environ.get("PIXABAY_API_KEY")
    if not key: raise RuntimeError("PIXABAY_API_KEY not set (see configs/env.example)")
    query = _trim_query(query)
    s = _session()
    if media == "video":
        r = s.get("https://pixabay.com/api/videos/",
                  params={"key": key, "q": query, "per_page": per_page}, timeout=30)
        r.raise_for_status()
        out = []
        for h in r.json().get("hits", []):
            renditions = [f for f in (h.get("videos", {}).get(k) or {} for k in ("large", "medium")) if f.get("url")]
            # Rank by the best rendition (unchanged ordering) but download the smallest one that is
            # still >= min_width: the output is 1080p, and external bandwidth is ~0.3 MB/s.
            best = max((f.get("width") or 0) for f in renditions) if renditions else 0
            usable = sorted((f for f in renditions if (f.get("width") or 0) >= min_width),
                            key=lambda f: f.get("width") or 0)
            if not usable: continue
            f = usable[0]
            out.append({"source": "pixabay", "kind": "video", "id": h["id"],
                        "url": f.get("url"), "width": f.get("width"), "height": f.get("height"),
                        "max_width": best,
                        "duration": h.get("duration"), "tags": h.get("tags"),
                        "page": h.get("pageURL"), "credit": h.get("user")})
        return out
    r = s.get("https://pixabay.com/api/",
              params={"key": key, "q": query, "image_type": "photo", "per_page": per_page}, timeout=30)
    r.raise_for_status()
    return [{"source": "pixabay", "kind": "image", "id": h["id"], "url": h.get("largeImageURL"),
             "width": h.get("imageWidth"), "height": h.get("imageHeight"), "tags": h.get("tags"),
             "page": h.get("pageURL"), "credit": h.get("user")}
            for h in r.json().get("hits", [])]

def search_pexels(query, media="video", per_page=10, min_width=1920):
    key = os.environ.get("PEXELS_API_KEY")
    if not key: raise RuntimeError("PEXELS_API_KEY not set (see configs/env.example)")
    s = _session(); h = {"Authorization": key}
    if media == "video":
        r = s.get("https://api.pexels.com/videos/search", headers=h,
                  params={"query": query, "per_page": per_page}, timeout=30)
        r.raise_for_status()
        out = []
        for v in r.json().get("videos", []):
            files = sorted([f for f in v.get("video_files", []) if (f.get("width") or 0) >= min_width],
                           key=lambda x: x.get("width") or 0)
            if not files: continue
            # Smallest rendition >= min_width (a 4K file is ~6x the bytes of its 1080p one).
            f = files[0]
            out.append({"source": "pexels", "kind": "video", "id": v["id"], "url": f.get("link"),
                        "width": f.get("width"), "height": f.get("height"),
                        "max_width": files[-1].get("width"),
                        "duration": v.get("duration"), "tags": v.get("alt") or "",
                        "page": v.get("url"), "credit": (v.get("user") or {}).get("name")})
        return out
    r = s.get("https://api.pexels.com/v1/search", headers=h,
              params={"query": query, "per_page": per_page}, timeout=30)
    r.raise_for_status()
    return [{"source": "pexels", "kind": "image", "id": p["id"],
             "url": (p.get("src") or {}).get("large2x"), "width": p.get("width"),
             "height": p.get("height"), "tags": p.get("alt") or "", "page": p.get("url"),
             "credit": (p.get("user") or {}).get("name")}
            for p in r.json().get("photos", [])]

def search_stock(query, media="video", per_page=10, min_width=1920):
    """Stock candidates, with bounded Free-only Mixkit music/video retrieval."""
    # Optional extra provider: drop a module exposing `search_stock(query, media, per_page, min_width)`
    # at asset_library/extra_stock.py (not shipped) to add more stock sources.
    try:
        from asset_library.extra_stock import search_stock as search_extra
        extra = (search_extra,)
    except ModuleNotFoundError as exc:
        if exc.name not in ('asset_library', 'asset_library.extra_stock'):
            raise
        extra = ()
    out = []
    providers = extra if media == 'audio' else (search_pexels, search_pixabay) + extra
    for fn in providers:
        try: out += fn(query, media=media, per_page=per_page, min_width=min_width)
        except Exception as e: print(f"  ! {fn.__name__}: {type(e).__name__}")
    # Order by the best available rendition, as before the smallest-rendition download change.
    return sorted(out, key=lambda d: -(d.get("max_width") or d.get("width") or 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--source", choices=["local", "stock", "both"], default="both")
    ap.add_argument("--class", dest="aclass", choices=["semantic", "effect", "mask", "audio"])
    ap.add_argument("--style", choices=["live_action", "illustration", "3d_render", "graphic"])
    ap.add_argument("--media", choices=["video", "image", "audio"])
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    if args.source in ("local", "both"):
        t0 = time.time()
        rs = search_local(args.db, args.query, aclass=args.aclass, style=args.style,
                          media_type=args.media, top_k=args.top_k)
        print(f"\n=== LOCAL (local library) '{args.query}' "
              f"class={args.aclass or '*'} style={args.style or '*'} — {time.time()-t0:.1f}s ===")
        for r in rs:
            dim = f"{r['width']}x{r['height']}" if r["width"] else "-"
            dur = f"{r['duration_seconds']:.1f}s" if r["duration_seconds"] else "-"
            flags = "".join(["A" if r["has_alpha"] else "", "K" if r["needs_chroma_key"] else "",
                             "M" if r["mask_pair_of"] else ""])
            print(f"  {r['score']:.3f} (v{r['vec']:.2f}/k{r['lex']:.2f}) [{r['aclass']}/{r['style']}"
                  f"{'/'+flags if flags else ''}] {r['name'][:34]:34} {dim:>10} {dur:>6}")
            print(f"        {(r['caption'] or '')[:105]}")
    if args.source in ("stock", "both"):
        media = args.media if args.media in ("video", "image") else "video"
        t0 = time.time()
        rs = search_stock(args.query, media=media, per_page=5)
        print(f"\n=== STOCK (Pexels+Pixabay) '{args.query}' {media} — {time.time()-t0:.1f}s ===")
        for r in rs[:args.top_k]:
            print(f"  [{r['source']}/{r['kind']}] {r['width']}x{r['height']} "
                  f"{str(r.get('duration') or '-'):>4}s by {str(r.get('credit'))[:18]:18} "
                  f"{str(r.get('tags'))[:52]}")

if __name__ == "__main__":
    main()
