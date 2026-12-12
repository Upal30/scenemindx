# Datasets & Benchmarks

No raw third-party videos or private surveillance recordings are bundled in this repository.

## Benchmarks Referenced in Active Model Training & Evaluation

| Dataset | Role in SceneMindX | License / Access | Official Source |
|---|---|---|---|
| **ActivityNet Captions** | F01, F02, F03, F07, F08 proxy training & temporal benchmarks | MIT / Research (YouTube URLs) | https://cs.stanford.edu/people/ranjaykrishna/densevid/ |
| **NExT-QA** | F07 Semantic Causal VideoQA (`V10` Acc `0.5053`) | Research / YFCC100M | https://github.com/doc-doc/NExT-QA |
| **NExT-GQA** | F10 HDEAP human-evidence localization & held-out Platt calibration (`180` source videos, `90/90` video-disjoint split, ECE `0.0297` @ IoU>=0.30) | Research | https://github.com/doc-doc/NExT-GQA |
| **TempCompass** | Phase 6.6 Round 2 F02 QA calibration (`Platt ECE 0.0534`), F03 reversal audit (`Acc 0.4878`), and 101-item HITL pre-annotation queue | Research (HuggingFace) | https://huggingface.co/datasets/lmms-lab/TempCompass |
| **COCO (2017)** | Upstream pretraining for `SSDLite320 MobileNetV3-Large` | CC BY 4.0 | https://cocodataset.org/ |
| **Kinetics-400** | Upstream pretraining for `torchvision R3D-18` | CC BY 4.0 | https://github.com/cvdfoundation/kinetics-dataset |
| **MSMT17** | Upstream pretraining for `OSNet-AIN` person ReID | Research | https://www.pkuvmc.com/dataset.html |
