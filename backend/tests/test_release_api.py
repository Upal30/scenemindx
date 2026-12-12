"""
SceneMindX Release — Lightweight Backend, Security, Manifest & Hygiene Test Suite.
Runs cleanly without requiring GPU hardware or external multi-GB pretrained downloads.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
RUNTIME_ROOT = BACKEND_ROOT / "runtime"
EXPLAIN_ROOT = BACKEND_ROOT / "explanation_engine"
for p in (str(BACKEND_ROOT), str(RUNTIME_ROOT), str(EXPLAIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.server import app
from explanation_service.explanation_engine import SceneMindExplanationEngine
from explanation_service.schemas import ExplanationLanguage, ExplanationMode, ExplanationRequest
from feature_13_rag.evidence_chunker import chunk_analysis_outputs
from feature_13_rag.evidence_store import SQLiteEvidenceStore

client = TestClient(app)


def test_health_registry_reports_and_zero_path_leakage() -> None:
    r_health = client.get("/api/v1/system/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["production_ready"] is False
    assert "E:\\" not in json.dumps(h)

    r_reg = client.get("/api/v1/models/registry")
    assert r_reg.status_code == 200
    assert len(r_reg.json()["features"]) == 12

    r_rep = client.get("/api/v1/research/reports")
    assert r_rep.status_code == 200
    assert "E:\\" not in json.dumps(r_rep.json())

    r_rag = client.get("/api/v1/rag/health")
    assert r_rag.status_code == 200
    assert r_rag.json()["status"] == "HEALTHY"


def test_upload_validation_rejects_disallowed_extension_and_empty_file() -> None:
    r_bad_ext = client.post(
        "/api/v1/video/upload",
        files={"file": ("malware.exe", b"not a video", "application/octet-stream")},
    )
    assert r_bad_ext.status_code == 400

    r_empty = client.post(
        "/api/v1/video/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert r_empty.status_code == 400


def test_manifest_and_bundled_checkpoints_sha256() -> None:
    manifest = json.loads((REPO_ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["models"]) >= 14
    bundled = [m for m in manifest["models"] if m["redistribution_status"] == "bundled_in_repo"]
    assert len(bundled) == 13  # 12 active .pt checkpoints + OSNet-AIN ONNX
    for entry in bundled:
        fpath = REPO_ROOT / entry["relative_path"]
        assert fpath.is_file(), f"Missing bundled model: {entry['relative_path']}"
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual == entry["sha256"], f"SHA256 mismatch for {entry['relative_path']}"


def test_f13_chunking_sqlite_and_bilingual_explanation_grounding(tmp_path: Path) -> None:
    sample_payload = {
        "status": "OK",
        "orchestrator_result": {
            "video_id": "vid_unit_test",
            "video_duration_seconds": 10.0,
            "execution_plan": {"selected_features": ["01", "05"]},
            "feature_outputs": {
                "01": {
                    "timeline": [
                        {
                            "event_id": "tl_evt_001",
                            "start_seconds": 0.0,
                            "end_seconds": 5.0,
                            "boundary_score": 0.62,
                            "confidence": 0.55,
                            "description": "Tracked person (trk_0001) active in foreground [0.0s-5.0s]",
                            "top_action": "uncertain_action",
                            "observed_objects": ["person"],
                        }
                    ]
                },
                "05": {
                    "tracks": [
                        {
                            "track_id": "trk_0001",
                            "object_class": "person",
                            "first_timestamp": 0.0,
                            "last_timestamp": 5.0,
                            "mean_detection_confidence": 0.94,
                            "bbox_history": [
                                {"frame_id": 0, "timestamp_seconds": 0.0, "bbox_xyxy": [100, 100, 300, 500], "confidence": 0.94},
                                {"frame_id": 30, "timestamp_seconds": 1.0, "bbox_xyxy": [105, 100, 305, 500], "confidence": 0.95},
                            ],
                        }
                    ],
                    "person_metrics": {
                        "person_detections_total": 2,
                        "unique_person_track_ids": 1,
                        "max_simultaneous_person_tracks": 1,
                        "track_fragmentation_count": 0,
                    },
                },
            },
            "cross_feature_reasoning": {
                "unified_graph": {"nodes": [], "edges": []},
                "evidence_fusion": {"supporting_evidence": [], "potential_counter_signals": []},
            },
        },
    }

    chunks = chunk_analysis_outputs("vid_unit_test", sample_payload, tenant_id="default_tenant")
    assert len(chunks) >= 2
    store = SQLiteEvidenceStore(db_path=tmp_path / "test_rag.sqlite3")
    assert store.db_path.is_file()

    explainer = SceneMindExplanationEngine()
    res_en = explainer.explain(
        ExplanationRequest(
            video_id="vid_unit_test",
            language=ExplanationLanguage.EN,
            mode=ExplanationMode.DETAILED,
            analysis_payload=sample_payload,
        )
    )
    assert "Unique Person Track IDs = 1" in " ".join(res_en.detailed_analysis)
    res_bn = explainer.explain(
        ExplanationRequest(
            video_id="vid_unit_test",
            language=ExplanationLanguage.BN,
            mode=ExplanationMode.DETAILED,
            analysis_payload=sample_payload,
        )
    )
    assert "1টি অবজেক্ট ট্র্যাক" in res_bn.quick_summary


def test_zero_hardcoded_local_machine_paths_in_release() -> None:
    pat = re.compile(r"E:\\\\|E:/|New_SceneMindX_final|SceneMindX_Model_Cache|C:\\\\Users", re.IGNORECASE)
    for f in (REPO_ROOT / "backend").rglob("*.py"):
        if "test_release_api.py" in f.name:
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        assert not pat.search(txt), f"Hardcoded local machine path found in {f}"
