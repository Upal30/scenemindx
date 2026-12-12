"""Exact feature-contract mathematics preserving V7/V8/V9/V10 compatibility.

All functions match the verified tensor contracts of the untouched checkpoints in
models/active_checkpoints/ without modifying any original files.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

BINS = 16
CLIP_LEN = 8
CLIP_D = 512
VIDEO_D = 512


def unit(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)


def iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(1e-8, max(a[1], b[1]) - min(a[0], b[0]))
    return float(inter / union)


def cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    denom = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-7)
    return np.sum(a * b, axis=-1) / denom


def _desc5(a: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            a.mean(-1),
            a.std(-1),
            np.mean(np.abs(a), -1),
            np.sqrt(np.mean(a * a, -1)),
            np.max(np.abs(a), -1),
        ],
        axis=-1,
    )


def _desc4(a: np.ndarray) -> np.ndarray:
    return np.stack(
        [a.mean(-1), a.std(-1), np.abs(a).mean(-1), np.max(np.abs(a), axis=-1)],
        axis=-1,
    )


def proposals(n: int = BINS) -> List[Tuple[float, float]]:
    widths = sorted(set([1, 2, 3, 4, 6, 8, 12, n]))
    return [(i / n, (i + w) / n) for w in widths if w <= n for i in range(n - w + 1)]


def pool(v: np.ndarray, s: float, e: float) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = len(v)
    weights = np.maximum(
        0.0, np.minimum(e, (np.arange(n) + 1) / n) - np.maximum(s, np.arange(n) / n)
    )
    if weights.sum() <= 0:
        weights[np.clip(int((s + e) * n / 2), 0, n - 1)] = 1.0
    p = np.average(v, axis=0, weights=weights).astype(np.float32)
    return np.concatenate([unit(p[:CLIP_D]), unit(p[CLIP_D:])])


def event_token(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.concatenate([v, t]).astype(np.float32)


def timeline_feature(v: np.ndarray, s: float, e: float) -> np.ndarray:
    z = pool(v, s, e)
    w = 1.0 / len(v)
    left = pool(v, max(0.0, s - w), s) if s > 0 else z
    right = pool(v, e, min(1.0, e + w)) if e < 1 else z
    return np.concatenate([z, np.abs(z - left), np.abs(z - right), [e - s]]).astype(np.float32)


def replay_feature(v: np.ndarray, t: np.ndarray, s: float, e: float) -> np.ndarray:
    z = pool(v, s, e)
    a = z[:CLIP_D]
    return np.concatenate([z, t, np.abs(a - t), a * t, [e - s]]).astype(np.float32)


def hdeap_v8_feature(
    v: np.ndarray, h1: np.ndarray, h2: np.ndarray, s: float, e: float
) -> np.ndarray:
    a = pool(v, s, e)[:CLIP_D]
    return np.concatenate(
        [a, (h1 + h2) / 2.0, np.abs(h1 - h2), np.abs(a * h1 - a * h2), [e - s]]
    ).astype(np.float32)


def grounding_feature(crop: np.ndarray, text: np.ndarray) -> np.ndarray:
    return np.concatenate([crop, text, np.abs(crop - text), crop * text]).astype(np.float32)


def track_token(appearance: np.ndarray, box: Tuple[float, float, float, float], relative_time: float) -> np.ndarray:
    return np.concatenate(
        [np.asarray(appearance, np.float32), np.asarray(box, np.float32), [float(relative_time)]]
    ).astype(np.float32)


def temporal_aux(
    v: np.ndarray,
    s: float,
    e: float,
    h1: Optional[np.ndarray] = None,
    h2: Optional[np.ndarray] = None,
) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = len(v)
    z = pool(v, s, e)
    center = (np.arange(n) + 0.5) / n
    inside = (center >= s) & (center < e)
    if not inside.any():
        inside[int(np.argmin(np.abs(center - (s + e) / 2.0)))] = True
    left = pool(v, max(0.0, s - 2.0 / n), s) if s > 0 else z
    right = pool(v, e, min(1.0, e + 2.0 / n)) if e < 1 else z
    allp = pool(v, 0.0, 1.0)
    res: List[float] = [float(e - s)]

    for off in (0, 512):
        p = v[:, off : off + 512]
        a = z[off : off + 512]
        l = left[off : off + 512]
        r = right[off : off + 512]
        sim = cos_sim(p, a)
        local = sim[inside]
        outer = sim[~inside]
        res.extend(
            [
                float(local.mean()),
                float(local.min()),
                float(local.std()),
                float(outer.mean()) if outer.size else float(local.mean()),
                float(cos_sim(a, l)),
                float(cos_sim(a, r)),
                float(cos_sim(l, r)),
                float(cos_sim(a, allp[off : off + 512])),
            ]
        )

    if h1 is not None:
        p = v[:, :512]
        sim = cos_sim(p, h1)
        inside_s = sim[inside]
        outside = sim[~inside]
        res.extend(
            [
                float(cos_sim(z[:512], h1)),
                float(inside_s.mean()),
                float(inside_s.max()),
                float(inside_s.std()),
                float(outside.mean()) if outside.size else float(inside_s.mean()),
                float(sim.max()),
                float(sim.mean()),
                float(cos_sim(left[:512], h1)),
                float(cos_sim(right[:512], h1)),
            ]
        )

    if h2 is not None:
        sim2 = cos_sim(v[:, :512], h2)
        sim1 = cos_sim(v[:, :512], h1)
        res = res[:-9]
        margin = np.abs(sim1 - sim2)
        j = margin[inside]
        o = margin[~inside]
        a_s = float(cos_sim(z[:512], h1))
        b_s = float(cos_sim(z[:512], h2))
        res.extend(
            [
                max(a_s, b_s),
                min(a_s, b_s),
                abs(a_s - b_s),
                float(j.mean()),
                float(j.max()),
                float(j.std()),
                float(o.mean()) if o.size else float(j.mean()),
                float(margin.mean()),
                float(margin.max()),
                float(cos_sim(h1, h2)),
            ]
        )
    return np.asarray(res, np.float32)


def track_aux(reid_tokens: np.ndarray, available: bool) -> np.ndarray:
    if not available:
        return np.zeros(5, np.float32)
    a = np.asarray(reid_tokens, np.float32)
    first = a[0]
    last = a[-1]
    mid = a[1] if len(a) > 2 else first
    return np.asarray(
        [
            1.0,
            float(cos_sim(first, last)),
            float(cos_sim(mid, last)),
            float(cos_sim(unit(first + mid), last)),
            float(cos_sim(first, mid)),
        ],
        np.float32,
    )


def compact_features(fid: int, raw: np.ndarray, aux: Optional[np.ndarray] = None) -> np.ndarray:
    x = np.asarray(raw, np.float32)
    if x.ndim == 2:
        x = x[:, None, :]
    if x.ndim != 3:
        raise ValueError(f"Expected (N, T, D) raw tokens, got shape {x.shape}")
    z = x[:, 0]
    c: List[np.ndarray] = []

    if fid == 1:
        c = [_desc5(z[:, i : i + 512]) for i in range(0, 3072, 512)] + [z[:, -1:]]
    elif fid in (2, 3, 7):
        for i in range(x.shape[1]):
            a = x[:, i]
            c.append(cos_sim(a[:, :512], a[:, 1024:1536])[:, None])
        for i in range(x.shape[1]):
            for j in range(i + 1, x.shape[1]):
                a, b = x[:, i], x[:, j]
                for off in (0, 512, 1024):
                    u, v_vec = a[:, off : off + 512], b[:, off : off + 512]
                    c.extend([cos_sim(u, v_vec)[:, None], _desc5(u - v_vec)])
                c.extend(
                    [
                        cos_sim(a[:, :512], b[:, 1024:1536])[:, None],
                        cos_sim(b[:, :512], a[:, 1024:1536])[:, None],
                    ]
                )
    elif fid in (4, 5, 9):
        app = x[:, :, :512]
        box = x[:, :, 512:516]
        t = x[:, :, 516]
        cen = box[:, :, :2] + box[:, :, 2:] / 2.0
        for i in range(x.shape[1]):
            for j in range(i + 1, x.shape[1]):
                a_b, b_b = box[:, i], box[:, j]
                d = cen[:, j] - cen[:, i]
                scale = np.maximum((a_b[:, 2:] + b_b[:, 2:]) / 2.0, 1e-4)
                inter = np.maximum(
                    0.0,
                    np.minimum(a_b[:, :2] + a_b[:, 2:], b_b[:, :2] + b_b[:, 2:])
                    - np.maximum(a_b[:, :2], b_b[:, :2]),
                ).prod(-1)
                ov = inter / np.maximum(
                    a_b[:, 2:].prod(-1) + b_b[:, 2:].prod(-1) - inter, 1e-8
                )
                c.extend(
                    [
                        cos_sim(app[:, i], app[:, j])[:, None],
                        d,
                        np.abs(d),
                        np.abs(d) / scale,
                        np.linalg.norm(d, axis=-1)[:, None],
                        np.abs(np.log(np.maximum(a_b[:, 2:], 1e-5) / np.maximum(b_b[:, 2:], 1e-5))),
                        ov[:, None],
                        (t[:, j] - t[:, i])[:, None],
                    ]
                )
        if x.shape[1] == 3:
            ratio = np.clip((t[:, 2] - t[:, 1]) / np.maximum(t[:, 1] - t[:, 0], 1e-4), 0.0, 20.0)
            est = cen[:, 1] + (cen[:, 1] - cen[:, 0]) * ratio[:, None]
            err = cen[:, 2] - est
            c.extend(
                [
                    err,
                    np.abs(err) / np.maximum(box[:, 2, 2:], 1e-4),
                    np.linalg.norm(err, axis=-1)[:, None],
                    cos_sim(unit(app[:, 0] + app[:, 1]), app[:, 2])[:, None],
                ]
            )
    elif fid == 6:
        c = [
            cos_sim(z[:, :512], z[:, 512:1024])[:, None],
            _desc5(z[:, 1024:1536]),
            _desc5(z[:, 1536:2048]),
        ]
    elif fid == 8:
        c = [
            cos_sim(z[:, :512], z[:, 1024:1536])[:, None],
            _desc5(z[:, 1536:2048]),
            _desc5(z[:, 2048:2560]),
            z[:, -1:],
        ]
    elif fid == 10:
        c = [_desc5(z[:, i : i + 512]) for i in range(0, 2048, 512)] + [z[:, -1:]]
    else:
        raise ValueError(f"Unknown feature id: {fid}")

    if aux is not None:
        a_arr = np.asarray(aux, np.float32)
        if a_arr.ndim != 2 or len(a_arr) != len(x):
            raise ValueError(f"Aux shape mismatch: {a_arr.shape} vs {len(x)}")
        if a_arr.shape[1]:
            c.append(a_arr)

    return np.clip(np.concatenate(c, axis=1).astype(np.float32), -100.0, 100.0)


def relative_features(x: np.ndarray, queries: List[str]) -> np.ndarray:
    x = np.asarray(x, np.float32)
    groups: dict[str, list[int]] = {}
    for i, q in enumerate(queries):
        groups.setdefault(str(q), []).append(i)
    center = np.empty_like(x)
    for rows in groups.values():
        a = x[rows]
        center[rows] = a - a.mean(0, keepdims=True)
    return np.concatenate([x, center], axis=1).astype(np.float32)


def chain_features(raw: np.ndarray, sem: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, np.float32)
    sem = np.asarray(sem, np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (3, 1536) or sem.ndim != 3 or sem.shape[:2] != raw.shape[:2]:
        raise ValueError(f"Chain input contract mismatch: raw={raw.shape}, sem={sem.shape}")
    a = compact_features(7, raw, np.empty((len(raw), 0), np.float32))
    cols = [a]
    for z in [raw[:, :, :512], raw[:, :, 512:1024], raw[:, :, 1024:1536], sem]:
        x0, b0, c0 = z[:, 0], z[:, 1], z[:, 2]
        ab, bc, ac = cos_sim(x0, b0), cos_sim(b0, c0), cos_sim(x0, c0)
        cols.extend(
            [
                np.stack(
                    [ab, bc, ac, bc - ac, bc - ab, cos_sim(x0 + b0, c0), cos_sim(b0 - x0, c0 - b0)],
                    axis=-1,
                ),
                _desc4((c0 - b0) - (b0 - x0)),
            ]
        )
    for j in range(3):
        for k in range(3):
            cols.append(cos_sim(raw[:, j, :512], raw[:, k, 1024:1536])[:, None])
    ans = np.concatenate(cols, axis=1).astype(np.float32)
    if not np.isfinite(ans).all():
        raise ValueError("Nonfinite chain features")
    return ans


def qa_features_var(
    v: np.ndarray,
    q: np.ndarray,
    a: np.ndarray,
    qa: np.ndarray,
    sq: np.ndarray,
    sa: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(v, np.float32)
    q = np.asarray(q, np.float32)
    a = np.asarray(a, np.float32)
    qa = np.asarray(qa, np.float32)
    sq = np.asarray(sq, np.float32)
    sa = np.asarray(sa, np.float32)
    if v.ndim != 2 or v.shape[1] != 1024 or a.ndim != 2 or a.shape[1] != 512 or qa.shape != a.shape or len(a) < 2:
        raise ValueError("QA input contract mismatch")

    tf = np.concatenate(
        [
            cos_sim(a, q)[..., None],
            cos_sim(qa, q)[..., None],
            cos_sim(qa, a)[..., None],
            cos_sim(sa, sq)[..., None],
            _desc4(a - q),
            _desc4(sa - sq),
            sa,
            qa,
        ],
        axis=1,
    )
    vimg = unit(v[:, :512])
    vmot = unit(v[:, 512:])
    sim_a = a @ vimg.T
    sim_qa = qa @ vimg.T
    sim_q = vimg @ q
    cols = [tf, sim_a, sim_qa, sim_a * sim_q[None, :], np.tile(sim_q, (len(a), 1))]
    half = max(1, len(v) // 2)
    for sim in [sim_a, sim_qa]:
        cols.append(
            np.stack(
                [
                    sim.mean(1),
                    sim.max(1),
                    sim.min(1),
                    sim.std(1),
                    sim[:, :half].mean(1),
                    sim[:, half:].mean(1),
                    sim[:, half:].mean(1) - sim[:, :half].mean(1),
                ],
                axis=1,
            )
        )
        w = np.exp(8.0 * (sim - sim.max(1, keepdims=True)))
        w /= w.sum(1, keepdims=True)
        z = unit(w @ vimg)
        cols.append(np.stack([cos_sim(z, a), cos_sim(z, qa), cos_sim(z, q)], axis=1))
        motion = np.r_[0.0, 1.0 - cos_sim(vmot[1:], vmot[:-1])]
        cols.append((w @ motion)[:, None])

    ans = np.concatenate(cols, axis=1).astype(np.float32)
    if not np.isfinite(ans).all() or not np.isfinite(tf).all():
        raise ValueError("Nonfinite QA features")
    return ans, tf.astype(np.float32), sim_qa.mean(1).astype(np.float32)


def evidence_windows(n: int = 8) -> List[Tuple[float, float]]:
    return [(i / n, j / n) for i in range(n) for j in range(i + 1, n + 1)]


def evidence_features(
    v: np.ndarray, q: np.ndarray, h: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    v = np.asarray(v, np.float32)
    a = unit(v[:, :512])
    m = unit(v[:, 512:])
    n = len(v)
    q_u = unit(q)
    h_u = unit(h)
    sq = a @ q_u
    sh = a @ h_u
    change = np.r_[0.0, 1.0 - cos_sim(m[1:], m[:-1])]
    wins = evidence_windows(n)
    x_rows = []
    base = []
    for s, e in wins:
        i = int(round(s * n))
        j = int(round(e * n))
        z = unit(a[i:j].mean(0))
        sm = unit(m[i:j].mean(0))
        outside = np.r_[np.arange(i), np.arange(j, n)].astype(int)

        def _stats(t_arr: np.ndarray) -> List[float]:
            w_arr = t_arr[i:j]
            out_mean = float(t_arr[outside].mean()) if len(outside) else float(t_arr.mean())
            return [
                float(w_arr.mean()),
                float(w_arr.max()),
                float(w_arr.min()),
                float(w_arr.std()),
                float(w_arr.mean() - out_mean),
            ]

        x_rows.append(
            [
                *_stats(sq),
                *_stats(sh),
                *_stats(sq * sh),
                float(z @ q_u),
                float(z @ h_u),
                float(cos_sim(sm, unit(m.mean(0)))),
                float(change[i:j].mean()),
                float(change[i:j].max()),
                float(e - s),
            ]
        )
        base.append(float((sq[i:j].mean() + sh[i:j].mean()) / 2.0))
    return np.asarray(x_rows, np.float32), np.asarray(base, np.float32), wins


def greedy_evidence(scores: np.ndarray, windows: List[Tuple[float, float]], k: int = 3) -> List[int]:
    chosen: List[int] = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if all(iou(windows[int(i)], windows[j]) < 0.5 for j in chosen):
            chosen.append(int(i))
        if len(chosen) >= k:
            break
    return chosen


def build_temporal_event_chain(events: List[dict]) -> dict:
    """Deterministic chronology from supplied/predicted timestamps (NOT causal inference)."""
    nodes = []
    for i, e in enumerate(events):
        a = float(e["start_seconds"])
        b = float(e["end_seconds"])
        if not np.isfinite([a, b]).all() or not (0.0 <= a <= b):
            raise ValueError(f"Invalid event timestamp: {a}..{b}")
        nodes.append(
            {
                "id": e.get("id", e.get("event_id", f"ev_{i}")),
                "start_seconds": a,
                "end_seconds": b,
                "caption": str(e.get("caption") or ""),
            }
        )
    nodes.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
    edges = []
    for a, b in zip(nodes, nodes[1:]):
        rel = "overlaps" if b["start_seconds"] < a["end_seconds"] else "before"
        edges.append(
            {
                "from": a["id"],
                "to": b["id"],
                "relation": rel,
                "temporal_gap_seconds": round(b["start_seconds"] - a["end_seconds"], 4),
            }
        )
    return {
        "events": nodes,
        "adjacent_edges": edges,
        "warning": "Deterministic timestamp chronology; temporal links are not proven causal links.",
    }
