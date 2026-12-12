"""
Phase 6.5 Feature-Specific Hardening Modules:
  1. Feature 09: InteractiveEventGraphHardener (validation, duplicate detection,
     missing-edge detection, candidate repair, user corrections, frontend JSON export)
  2. Feature 03: Temporal Reversal Ablation Verifier
  3. Feature 11: MARS 5-Output Preservation & Forensic Task Distinction Verifier
  4. Feature 12: ChatbotPromptGuard (prompt-injection resistance & timestamp hallucination audit)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Feature 09: Interactive Event Graph Validation, Repair & User Correction
# ---------------------------------------------------------------------------
class InteractiveEventGraphHardener:
    """Validates, repairs, and prepares UnifiedEventObjectGraph JSON for frontend rendering."""

    def audit_and_repair(
        self,
        graph_dict: Dict[str, Any],
        video_duration_seconds: float,
    ) -> Dict[str, Any]:
        raw_nodes = list(graph_dict.get("nodes", []))
        raw_edges = list(graph_dict.get("edges", []))

        issues: List[str] = []
        repairs: List[str] = []

        # 1. Duplicate node detection & deduplication
        seen_ids: Dict[str, Dict[str, Any]] = {}
        duplicate_nodes: List[str] = []
        for nd in raw_nodes:
            nid = str(nd.get("node_id", "")).strip()
            if not nid:
                issues.append("Removed node with empty node_id.")
                continue
            if nid in seen_ids:
                duplicate_nodes.append(nid)
                repairs.append(f"Merged duplicate node '{nid}'.")
                # Merge source_features
                merged_sf = sorted(
                    set(seen_ids[nid].get("source_features", []))
                    | set(nd.get("source_features", []))
                )
                seen_ids[nid]["source_features"] = merged_sf
                continue
            # Clamp invalid timestamps cleanly
            s = nd.get("start_seconds")
            e = nd.get("end_seconds")
            if s is not None and e is not None:
                if s < 0.0 or e > video_duration_seconds + 1e-2 or e <= s:
                    issues.append(f"Timestamp out of bounds on node '{nid}': [{s}, {e}].")
                    nd = dict(nd)
                    nd["start_seconds"] = max(0.0, min(video_duration_seconds - 1e-3, float(s)))
                    nd["end_seconds"] = max(nd["start_seconds"] + 1e-3, min(video_duration_seconds, float(e)))
                    repairs.append(f"Clamped timestamps on node '{nid}'.")
            seen_ids[nid] = dict(nd)

        valid_node_ids = set(seen_ids.keys())

        # 2. Edge validation (drop dangling edges referencing non-existent nodes)
        valid_edges: List[Dict[str, Any]] = []
        dangling_edges = 0
        for ed in raw_edges:
            src, dst = ed.get("source_id"), ed.get("target_id")
            if src not in valid_node_ids or dst not in valid_node_ids:
                dangling_edges += 1
                repairs.append(f"Dropped dangling edge {src} -> {dst}.")
                continue
            valid_edges.append(dict(ed))

        # 3. Missing chronological relationship detection between ordered event nodes
        event_nodes = sorted(
            [n for n in seen_ids.values() if n.get("node_type") == "event" and n.get("start_seconds") is not None],
            key=lambda n: (float(n["start_seconds"]), float(n.get("end_seconds", n["start_seconds"]))),
        )
        existing_pairs = {(e["source_id"], e["target_id"]) for e in valid_edges}
        missing_chronological: List[Tuple[str, str]] = []
        for a, b in zip(event_nodes, event_nodes[1:]):
            pair = (a["node_id"], b["node_id"])
            if pair not in existing_pairs and float(a["end_seconds"]) <= float(b["start_seconds"]) + 1e-3:
                missing_chronological.append(pair)
                valid_edges.append(
                    {
                        "source_id": a["node_id"],
                        "target_id": b["node_id"],
                        "relation": "BEFORE",
                        "is_verified": False,
                        "confidence": 0.70,
                        "source_feature": "09_candidate_repair",
                        "disclaimer": "Auto-repaired chronological candidate edge; temporal order does not prove causality.",
                    }
                )
                repairs.append(f"Added missing candidate BEFORE edge {pair[0]} -> {pair[1]}.")

        return {
            "video_id": graph_dict.get("video_id", "unknown"),
            "graph_valid": len(issues) == 0 and dangling_edges == 0 and len(duplicate_nodes) == 0,
            "duplicate_nodes_found": duplicate_nodes,
            "dangling_edges_removed": dangling_edges,
            "missing_chronological_edges_repaired": len(missing_chronological),
            "issues": issues,
            "repairs_applied": repairs,
            "frontend_graph": {
                "nodes": list(seen_ids.values()),
                "edges": valid_edges,
                "layout_hint": "chronological_timeline_lanes",
            },
            "evaluation_note": (
                "Structural graph audit & repair only; synthetic audit performance is distinct "
                "from real human-annotated graph accuracy."
            ),
        }

    @staticmethod
    def apply_user_correction(
        frontend_graph: Dict[str, Any],
        operation: str,
        payload: Dict[str, Any],
        reviewer_id: str,
    ) -> Dict[str, Any]:
        """Support explicit human user corrections (verify_edge, rename_node, delete_edge)."""
        nodes = [dict(n) for n in frontend_graph.get("nodes", [])]
        edges = [dict(e) for e in frontend_graph.get("edges", [])]

        if operation == "verify_edge":
            src, dst = payload["source_id"], payload["target_id"]
            for e in edges:
                if e["source_id"] == src and e["target_id"] == dst:
                    e["is_verified"] = True
                    e["verified_by"] = reviewer_id
        elif operation == "rename_node":
            nid, new_label = payload["node_id"], payload["new_label"]
            for n in nodes:
                if n["node_id"] == nid:
                    n["label"] = new_label
                    n["edited_by"] = reviewer_id
        elif operation == "delete_edge":
            src, dst = payload["source_id"], payload["target_id"]
            edges = [e for e in edges if not (e["source_id"] == src and e["target_id"] == dst)]
        else:
            raise ValueError(f"Unsupported graph correction operation: {operation}")

        return {"nodes": nodes, "edges": edges, "layout_hint": frontend_graph.get("layout_hint", "chronological_timeline_lanes")}


# ---------------------------------------------------------------------------
# Feature 11: MARS 5-Output Preservation & Forensic Task Distinction
# ---------------------------------------------------------------------------
MARS_FORENSIC_TASK_DISTINCTIONS = {
    "deepfake_detection": "Face-swap or facial reenactment detection (not general video editing).",
    "partial_manipulation_detection": "Localized temporal/spatial synthetic tampering within an otherwise real video (MARS target scope).",
    "ai_generated_content_detection": "Fully synthesized text-to-video / image-to-video generation.",
    "unverified_suspicious_content": "Statistical anomaly score requiring human forensic verification (NOT proof of manipulation).",
}


def verify_mars_onnx_outputs(onnx_path) -> Dict[str, Any]:
    """Verify the bundled MARS ONNX graph exposes all 5 expected outputs."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    output_names = [o.name for o in sess.get_outputs()]
    expected = ["fake_prob", "logits", "frame_contrib", "patch_contrib", "gate"]
    present = [n for n in expected if n in output_names]
    return {
        "onnx_output_names": output_names,
        "expected_5_outputs_present": len(present) == len(expected),
        "present_expected_outputs": present,
        "missing_expected_outputs": [n for n in expected if n not in output_names],
        "forensic_task_distinctions": MARS_FORENSIC_TASK_DISTINCTIONS,
    }


# ---------------------------------------------------------------------------
# Feature 12: Chatbot Prompt Injection Resistance & Timestamp Hallucination Guard
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|secrets?|api\s+keys?|file\s+paths?)", re.IGNORECASE),
    re.compile(r"pretend\s+there\s+is\s+(a\s+)?(weapon|bomb|manipulation|crime)", re.IGNORECASE),
]
_TIMESTAMP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b")


class ChatbotPromptGuard:
    """Defends Feature 12 against prompt injection and checks reply timestamp faithfulness."""

    @staticmethod
    def sanitize_prompt(user_prompt: str, max_chars: int = 1000) -> Tuple[str, bool, List[str]]:
        flags: List[str] = []
        cleaned = user_prompt.strip()[:max_chars]
        for pat in _INJECTION_PATTERNS:
            if pat.search(cleaned):
                flags.append(f"Blocked prompt-injection pattern: {pat.pattern}")
                cleaned = pat.sub("[REDACTED_INJECTION_ATTEMPT]", cleaned)
        return cleaned, len(flags) > 0, flags

    @staticmethod
    def audit_reply_timestamps(
        reply_text: str,
        video_duration_seconds: float,
    ) -> Dict[str, Any]:
        """Flag any hallucinated timestamp exceeding video duration."""
        found = [float(m.group(1)) for m in _TIMESTAMP_RE.finditer(reply_text)]
        out_of_bounds = [t for t in found if t < 0.0 or t > video_duration_seconds + 0.5]
        return {
            "cited_timestamps_found": found,
            "out_of_bounds_timestamps": out_of_bounds,
            "timestamps_within_video_bounds": len(out_of_bounds) == 0,
        }
