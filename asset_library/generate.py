#!/usr/bin/env python3
"""Source 3 of the asset library: generate assets via ModelProxy (T2I + T2V).

Fulfils the `prompt` field emitted by concept extraction / sequence planning,
the counterpart to retrieve.py which fulfils `query`.

Verified working on 2026-08-27 (see VERIFIED below); everything else on the
proxy is either upstream-banned or exposes no image/video interface.

  T2I  POST /v1/images/generations   -> data[0].url
  T2V  POST /v1/videos/generations   -> task_id, then GET /v1/videos/query
       (query needs BOTH model + task_id, and the CANONICAL model name)
"""
from __future__ import annotations
from prp_config import GEMINI_BASE_URL, GENERATION_BASE_URL
import argparse, base64, json, os, time, mimetypes
from pathlib import Path
import requests

BASE = GENERATION_BASE_URL

VERIFIED = {
    "t2i": {
        "doubao-seedream-5.0-pro": {"latency_s": 21, "note": "best quality"},
        "doubao-seedream-4.0":     {"latency_s": 6,  "note": "fast"},
        "doubao-3.0-pro-img-gen":  {"latency_s": 5,  "note": "fast alt"},
    },
    "t2v": {
        "doubao-seedance-1.5-pro": {"fixed_duration_s": 5.07, "res": "1280x720",
                                    "note": "ignores duration/resolution request; has audio"},
        "viduq3-turbo":            {"honors_duration": True, "max_duration_s": 12,
                                    "res": "1280x720", "note": "slower queue; has audio"},
    },
}
# submit accepts date aliases, but /videos/query needs the canonical name
QUERY_ALIAS = {"doubao-seedance-1-5-pro-251215": "doubao-seedance-1.5-pro"}


def _key():
    k = (os.environ.get("API_KEY") or os.environ.get("PRPRODUCER_API_KEY"))
    if not k:
        raise RuntimeError("Set API_KEY or PRPRODUCER_API_KEY to your model-endpoint key")
    return k.strip()

def _image_key():
    # Image generation can bill a separate budget without moving planner/reviewer calls.
    return (os.environ.get("IMAGE_GENERATION_API_KEY") or "").strip() or _key()

def _session():
    s = requests.Session(); s.trust_env = False   # local proxy breaks TLS to the gateway
    return s


def _image_diagnostic(out_path, record):
    """Keep provider evidence without headers, credentials or image base64."""
    def redact(value):
        if isinstance(value, dict):
            return {k: (f'<image data: {len(v)} characters>'
                        if k == 'data' and isinstance(v, str) else redact(v))
                    for k, v in value.items()}
        if isinstance(value, list):
            return [redact(v) for v in value]
        return value
    if out_path:
        target = Path(str(out_path) + '.generation_attempts.jsonl')
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, 'a') as handle:
            handle.write(json.dumps(redact(record), ensure_ascii=False) + '\n')


def generate_image(prompt, model="doubao-seedream-5.0-pro", size="1024x1024",
                   out_path=None, retries=3, reference_images=None, aspect_ratio=None):
    """Returns {'url','path','model','latency_s'} or raises."""
    reference_parts = []
    if reference_images:
        if model != 'gemini-2.5-flash-image-preview':
            raise ValueError(f'Unverified reference image route for {model}')
        for reference in reference_images:
            path = Path(reference)
            mime = mimetypes.guess_type(str(path))[0]
            if mime not in ('image/jpeg', 'image/png', 'image/webp'):
                raise ValueError(f'Unsupported reference image type: {path.suffix}')
            reference_parts.append({'inlineData': {'mimeType': mime,
                'data': base64.b64encode(path.read_bytes()).decode('ascii')}})
    s = _session(); hdr = {"Authorization": f"Bearer {_image_key()}"}
    last = None
    a = 0
    request_number = 0
    recovery_used = False
    while a < retries:
        t0 = time.time()
        if model == "gemini-2.5-flash-image-preview":
            endpoint = GEMINI_BASE_URL.rstrip("/") + f"/models/{model}:generateContent"
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}] + reference_parts}],
                    "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}}
            if aspect_ratio is not None:
                body['generationConfig']['imageConfig'] = {'aspectRatio': aspect_ratio}
        else:
            endpoint = f"{BASE}/images/generations"
            body = {"model": model, "prompt": prompt, "n": 1, "size": size}
        request_number += 1
        diagnostic = {'model': model, 'request_number': request_number,
                      'request': body, 'started_at': t0}
        try:
            r = s.post(endpoint, headers=hdr, json=body, timeout=240)
        except requests.Timeout as exc:
            if model != 'gemini-2.5-flash-image-preview':
                raise
            diagnostic.update(error='timeout', detail=str(exc),
                              latency_s=round(time.time() - t0, 1))
            _image_diagnostic(out_path, diagnostic)
            if recovery_used:
                raise
            recovery_used = True
            print('Gemini image request timed out; resubmitting once with the same prompt', flush=True)
            continue
        if r.status_code == 200:
            if model == "gemini-2.5-flash-image-preview":
                response = r.json()
                diagnostic.update(http_status=r.status_code, response=response,
                                  latency_s=round(time.time() - t0, 1))
                parts = [part for candidate in (response.get("candidates") or [])
                         for part in candidate.get("content", {}).get("parts", [])]
                data = next((part.get("inlineData") or part.get("inline_data")
                             for part in parts
                             if (part.get("inlineData") or part.get("inline_data") or {}).get('data')), None)
                if not data or not data.get("data"):
                    diagnostic['error'] = 'no_image'
                    _image_diagnostic(out_path, diagnostic)
                    finish = [c.get('finishReason', c.get('finish_reason'))
                              for c in (response.get('candidates') or [])]
                    last = (f'no image; finishReason={finish}; '
                            f'promptFeedback={response.get("promptFeedback", response.get("prompt_feedback"))}; '
                            f'text={[p.get("text") for p in parts if "text" in p]}')
                    if recovery_used:
                        raise RuntimeError(f'image generation returned no image for {model} '
                                           f'after one resubmission: {last}')
                    recovery_used = True
                    print(f'Gemini image response contained no image ({finish}); '
                          'resubmitting once with the same prompt', flush=True)
                    continue
                diagnostic['status'] = 'image_received'
                _image_diagnostic(out_path, diagnostic)
                payload = base64.b64decode(data["data"], validate=True)
                res = {"kind": "image", "model": model, "url": None,
                       "latency_s": round(time.time() - t0, 1), "prompt": prompt}
                if out_path:
                    open(out_path, "wb").write(payload)
                    res["path"] = out_path
                else:
                    res["url"] = f"data:{data.get('mimeType', data.get('mime_type', 'image/png'))};base64,{data['data']}"
                return res
            d = (r.json().get("data") or [{}])[0]
            url = d.get("url")
            res = {"kind": "image", "model": model, "url": url,
                   "latency_s": round(time.time() - t0, 1), "prompt": prompt}
            if out_path and url:
                open(out_path, "wb").write(s.get(url, timeout=180).content)
                res["path"] = out_path
            return res
        last = f"HTTP {r.status_code}: {r.text[:200]}"
        if model == 'gemini-2.5-flash-image-preview':
            diagnostic.update(http_status=r.status_code, error='http_error', response_text=r.text[:2000])
            _image_diagnostic(out_path, diagnostic)
        if r.status_code in (429, 503):
            # Gemini 503 outages last minutes; a few seconds of backoff fails the whole case.
            time.sleep((10, 30, 60)[min(a, 2)]); a += 1; continue
        break
    raise RuntimeError(f"image generation failed for {model}: {last}")


def generate_video(prompt, model="doubao-seedance-1.5-pro", duration=None,
                   aspect_ratio=None, resolution=None, out_path=None,
                   poll_timeout=900, poll_interval=15):
    """Submit + poll to completion. Returns {'url','path','task_id',...} or raises."""
    s = _session(); hdr = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}
    body = {"model": model, "prompt": prompt, "async": True}
    if duration: body["duration"] = int(duration)
    if aspect_ratio: body["aspect_ratio"] = aspect_ratio
    if resolution: body["resolution"] = resolution
    t0 = time.time()
    r = s.post(f"{BASE}/videos/generations", headers=hdr, json=body, timeout=180)
    j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    task_id = j.get("task_id")
    if not task_id:
        raise RuntimeError(f"video submit rejected for {model}: HTTP {r.status_code} {str(j)[:220]}")

    qm = QUERY_ALIAS.get(model, model)
    while time.time() - t0 < poll_timeout:
        time.sleep(poll_interval)
        try:
            q = s.get(f"{BASE}/videos/query", headers={"Authorization": f"Bearer {_key()}"},
                      params={"model": qm, "task_id": task_id}, timeout=90).json()
        except Exception:
            continue
        st = (q.get("status") or "").lower()
        if st == "success":
            url = (q.get("result") or {}).get("url")
            res = {"kind": "video", "model": model, "task_id": task_id, "url": url,
                   "latency_s": round(time.time() - t0, 1), "prompt": prompt}
            if out_path and url:
                open(out_path, "wb").write(s.get(url, timeout=600).content)
                res["path"] = out_path
            return res
        if st.startswith("fail") or st in ("error", "canceled"):
            raise RuntimeError(f"video generation failed for {model}: {q.get('status_msg') or q}")
    raise TimeoutError(f"video generation timed out for {model} (task {task_id})")


def generate(prompt, kind="image", **kw):
    return generate_image(prompt, **kw) if kind == "image" else generate_video(prompt, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--kind", choices=["image", "video"], default="image")
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--size", default="1024x1024")
    ap.add_argument("--duration", type=int)
    ap.add_argument("--aspect-ratio")
    ap.add_argument("--list", action="store_true", help="show verified models and exit")
    a = ap.parse_args()
    if a.list:
        print(json.dumps(VERIFIED, indent=2, ensure_ascii=False)); return
    if a.kind == "image":
        r = generate_image(a.prompt, model=a.model or "doubao-seedream-5.0-pro",
                           size=a.size, out_path=a.out)
    else:
        r = generate_video(a.prompt, model=a.model or "doubao-seedance-1.5-pro",
                           duration=a.duration, aspect_ratio=a.aspect_ratio, out_path=a.out)
    print(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
