#!/usr/bin/env python3
"""Rebuild the local library asset library (catalog_v2) from Gemini-3.5 captions.

Source: <work>/<case_id>/asset_captions.json (one record per asset, with a rich
VLM caption + visual_elements + alpha_or_matte_role + hard media_metadata incl.
pix_fmt and alpha_analysis).

Output: a SQLite catalog with one row per unique asset (dedup by sha256), an
FTS5 index over caption/name/theme, an empty embedding column for a later
semantic-retrieval pass, and a derived 4-way class:

    semantic | effect | mask | audio

Classification uses HARD signals (media_type, pix_fmt, transparent_fraction)
plus caption text -- NOT the free-text alpha_or_matte_role field, which is used
only as a weak hint. Green-screen/chroma assets are 'semantic' with a
needs_chroma_key flag.
"""
from __future__ import annotations
import argparse, json, os, sqlite3, sys, re

ALPHA_PIXFMT = ("yuva", "rgba", "argb", "abgr", "bgra", "ya8", "ya16", "gbrap")

CHROMA_KW = ("chroma", "green screen", "greenscreen", "green-screen", "chroma key", "chroma-key")
MASK_KW   = ("luma matte", "alpha matte", "track matte", "luma_matte", "matte_layer",
             "matte", "used as a mask", "used to mask", "masking effect", "reveal the underlying")
EFFECT_KW = ("overlay", "light leak", "lightleak", "particle", "glow", "bokeh", "flare",
             "lens flare", "texture", "grain", "dust", "smoke", "sparkle", "confetti",
             "vignette", "letterbox", "lower third", "lower-third", "transition", "wipe",
             "shimmer", "light streak", "light ray", "burst", "fade-in", "dissolve")


def has_alpha(media_meta: dict) -> tuple[bool, float]:
    max_tf = 0.0
    pix_alpha = False
    for s in (media_meta or {}).get("streams", []):
        pf = (s.get("pix_fmt") or "").lower()
        if any(t in pf for t in ALPHA_PIXFMT):
            pix_alpha = True
    for a in (media_meta or {}).get("alpha_analysis", []) or []:
        max_tf = max(max_tf, float(a.get("transparent_fraction", 0) or 0))
    return (pix_alpha or max_tf > 0.02), round(max_tf, 4)


def classify(media_type: str, role: str, cap_text: str, alpha: bool) -> tuple[str, dict, str]:
    """Return (class, flags, reason)."""
    if media_type == "audio":
        return "audio", {}, "media_type=audio"
    hay = (role + " || " + cap_text).lower()
    if any(k in hay for k in CHROMA_KW):
        return "semantic", {"needs_chroma_key": True}, "chroma/green-screen"
    # mask: matte intent (role is the strongest hint here, plus caption cues)
    if any(k in hay for k in MASK_KW):
        # a decorative 'overlay or matte' with obvious FX words leans effect;
        # otherwise treat matte language as a compositing mask
        if "matte" in hay or "mask" in hay:
            return "mask", {}, "matte/mask language"
    if alpha or any(k in hay for k in EFFECT_KW):
        return "effect", {}, "alpha overlay / effect keyword"
    return "semantic", {}, "opaque content, no fx cues"


def pack_name(source_path: str) -> str | None:
    m = re.search(r"/extracted/([^/]+)/", source_path or "")
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="cap number of case dirs (0=all)")
    ap.add_argument("--sample", type=int, default=0, help="random sample N case dirs")
    ap.add_argument("--seed", type=int, default=20260826)
    args = ap.parse_args()

    case_dirs = sorted(os.listdir(args.work_root))
    if args.sample:
        import random
        random.Random(args.seed).shuffle(case_dirs)
        case_dirs = case_dirs[:args.sample]
    rows: dict[str, dict] = {}       # sha256 -> row
    n_cases = 0
    n_seen = 0
    import collections
    cls_count = collections.Counter()
    mod_count = collections.Counter()

    for cid in case_dirs:
        if args.limit and n_cases >= args.limit:
            break
        p = os.path.join(args.work_root, cid, "asset_captions.json")
        if not os.path.exists(p):
            continue
        try:
            assets = json.load(open(p))
        except Exception:
            continue
        n_cases += 1
        for a in assets:
            n_seen += 1
            sha = a.get("sha256")
            if not sha:
                continue
            cap = a.get("caption") or {}
            cap_text = cap.get("caption") or ""
            ve = cap.get("visual_elements") or []
            role = cap.get("alpha_or_matte_role") or ""
            mm = a.get("media_metadata") or {}
            mt = a.get("media_type") or ""
            alpha, max_tf = has_alpha(mm)
            klass, flags, reason = classify(mt, role, cap_text + " " + " ".join(ve), alpha)
            if sha in rows:
                r = rows[sha]
                r["n_cases"] += 1
                if cid not in r["_cases"]:
                    r["_cases"].append(cid)
                continue
            # resolution/duration from first video/image stream
            w = h = None; pixfmt = None
            for s in mm.get("streams", []):
                if s.get("codec_type") == "video":
                    w, h, pixfmt = s.get("width"), s.get("height"), s.get("pix_fmt")
                    break
            mod_count[("audio" if mt == "audio" else "visual")] += 1
            cls_count[klass] += 1
            rows[sha] = {
                "sha256": sha, "asset_id": a.get("asset_id"), "name": a.get("name"),
                "source_path": a.get("source_path"), "pack_name": pack_name(a.get("source_path")),
                "media_type": mt, "modality": ("audio" if mt == "audio" else "visual"),
                "aclass": klass, "needs_chroma_key": int(bool(flags.get("needs_chroma_key"))),
                "class_reason": reason,
                "duration_seconds": mm.get("duration_seconds"),
                "width": w, "height": h, "pix_fmt": pixfmt,
                "has_alpha": int(alpha), "max_transparent_fraction": max_tf,
                "caption": cap_text, "visual_elements": json.dumps(ve, ensure_ascii=False),
                "alpha_or_matte_role_raw": role,
                "audio_characteristics": (cap.get("audio_characteristics") or None),
                "confidence": cap.get("confidence"),
                "n_cases": 1, "_cases": [cid],
            }
        sys.stdout.write(f"\r{n_cases} cases, {n_seen} seen, {len(rows)} unique")
        sys.stdout.flush()
    print()

    # write sqlite
    if os.path.exists(args.out):
        os.remove(args.out)
    con = sqlite3.connect(args.out)
    con.execute("""CREATE TABLE assets(
        sha256 TEXT PRIMARY KEY, asset_id TEXT, name TEXT, source_path TEXT, pack_name TEXT,
        media_type TEXT, modality TEXT, aclass TEXT, needs_chroma_key INT, class_reason TEXT,
        duration_seconds REAL, width INT, height INT, pix_fmt TEXT,
        has_alpha INT, max_transparent_fraction REAL,
        caption TEXT, visual_elements TEXT, alpha_or_matte_role_raw TEXT,
        audio_characteristics TEXT, confidence TEXT, n_cases INT, case_ids TEXT,
        embedding_model TEXT, embedding BLOB)""")
    con.execute("""CREATE VIRTUAL TABLE assets_fts USING fts5(
        sha256 UNINDEXED, name, caption, visual_elements, pack_name, aclass)""")
    for r in rows.values():
        con.execute("""INSERT INTO assets VALUES
            (:sha256,:asset_id,:name,:source_path,:pack_name,:media_type,:modality,:aclass,
             :needs_chroma_key,:class_reason,:duration_seconds,:width,:height,:pix_fmt,
             :has_alpha,:max_transparent_fraction,:caption,:visual_elements,
             :alpha_or_matte_role_raw,:audio_characteristics,:confidence,:n_cases,:case_ids,
             NULL,NULL)""",
            {**r, "case_ids": json.dumps(r.pop("_cases"))})
        con.execute("INSERT INTO assets_fts(sha256,name,caption,visual_elements,pack_name,aclass) "
                    "VALUES(?,?,?,?,?,?)",
                    (r["sha256"], r["name"], r["caption"], r["visual_elements"], r["pack_name"], r["aclass"]))
    con.commit()

    print(f"\ncases={n_cases} assets_seen={n_seen} unique(sha256)={len(rows)}")
    print("modality:", dict(mod_count))
    print("class:", dict(cls_count))
    print("chroma-flagged:", sum(1 for r in rows.values() if r["needs_chroma_key"]))
    # 2 examples per class
    by_cls = collections.defaultdict(list)
    for r in rows.values():
        by_cls[r["aclass"]].append(r)
    for k, lst in by_cls.items():
        print(f"\n--- {k} (n={len(lst)}) examples ---")
        for r in lst[:2]:
            print(f"  [{r['media_type']}] {r['name']} | alpha={r['has_alpha']} tf={r['max_transparent_fraction']} | reason={r['class_reason']}")
            print(f"     cap: {r['caption'][:160]}")
    con.close()


if __name__ == "__main__":
    main()
