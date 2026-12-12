# SceneMindX Model Assets

This directory holds the curated active SceneMindX checkpoints, QLoRA adapter, SHA256 checksums (`SHA256SUMS`), and machine-readable `manifest.json`.

## Directory Layout

- `active_checkpoints/` — 12 active project-owned `.pt` checkpoints (V7/V8/V10, `5.78 MB` total) + `ACTIVE_MODELS.json`.
- `adapters/feature_12_chatbot_adapter_fixed/` — Active F12 QLoRA adapter for `Qwen/Qwen3-1.7B` (`adapter_model.safetensors`, `66.55 MB`, tracked via Git LFS).
- `shared_pretrained/` — `osnet_ain_msmt17.onnx` (`8.34 MB`), MARS metadata (`mars/serving.json`, `mars/usual_ranges.fp16.json`), and download cache directories (`hf_cache/`, `torch_cache/`, `blip_image_captioning_base/`).

## Excluded Checkpoints

1. **Unpromoted experimental candidates:** The 4 Phase 6.6 Round 2 adapters (`feature_01_ucf101_adapter_v1.pt`, `feature_02_tempcompass_qa_adapter_v1.pt`, `feature_03_tempcompass_order_adapter_v1.pt`, `feature_10_hdeap_ranker_v1.pt`) failed promotion gates and are excluded.
2. **Large upstream pretrained backbones:** Downloaded cleanly from official HuggingFace Hub and PyTorch Hub via:
   ```bash
   python scripts/download_models.py            # Vision/audio/RAG backbones
   python scripts/download_models.py --include-llm  # Also Qwen3-1.7B & Qwen3-4B-Instruct
   ```
3. **Feature 11 MARS ONNX (`758.37 MB`):** Exceeds GitHub's 100 MB limit. To enable live F11 manipulation scans, place the authorized Vector Institute MARS ONNX export at:
   `models/active_checkpoints/feature_11_partial_ai_manipulation_localizer_v6.onnx`
   Expected SHA256: `16ca332bb82658ea0135fce6e11f7189562e46c137ecbaf6d06f688e6036a32c`.

## Integrity Verification

```bash
python scripts/verify_models.py --bundled-only   # CI / pre-download check
python scripts/verify_models.py                  # Full local check
```
