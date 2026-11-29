# GCP / Agent Platform phase: deep segmentation on many flood events

The desktop results showed that a U-Net trained on three AOIs from one pass did not
beat a VV threshold out of area: there were too few independent scenes. This phase
retrains on **Kuro Siwo** (43 manually annotated flood events, before/after Sentinel-1
GRD + DEM, CC BY) and asks whether many events fix that, using Google Cloud's
**Gemini Enterprise Agent Platform** (formerly Vertex AI) for pipelines, GPU training
jobs and the model registry.

Decisions (2026-11-28):

| Choice | Decision |
|---|---|
| Data | Kuro Siwo labelled GRD webdataset (Hugging Face `orion-ai-lab/Kuro-Siwo-Webdataset`): train_GRD ~47 GB (5 shards), test_GRD ~123 GB (12 shards) |
| Compute | Hybrid: develop and tune on the desktop GPU; final runs as Agent Platform Pipelines + GPU custom training jobs |
| Models | Our U-Net (`unet.py`) and TerraMind fine-tuned with TerraTorch, against `hgb_bal` and rule A |
| Where | Branch `geap-training`; a new GCP project (separate billing and IAM) |

## Phases

| Phase | What | Where | Done when |
|---|---|---|---|
| 0 spike | Inspect one train and one test shard; TerraMind smoke test on the GPU; create the GCP project, bucket and budget | desktop, GCP console | format confirmed, one TerraMind train step runs, bucket exists |
| 1 data | Download all labelled GRD shards; push to GCS; Kuro loader for `unet.py` (tiles, channels, mask classes, event split) | desktop, GCS | loader tests pass; per-event class shares tabulated |
| 2 desktop models | U-Net and TerraMind on Kuro's event split (27 train / 7 val / 10 test events); evaluate on Kuro test events **and on our six AOIs** (Sindh holdouts, Houston) against `hgb_bal` and rule A | desktop GPU | results table; the cross-dataset question answered |
| 3 Agent Platform | KFP pipeline: validate data → GPU custom training job (container in Artifact Registry) → evaluate → gated registration in the Agent Platform Model Registry | GCP | pipeline run reproduces the desktop numbers |

The key question is in phase 2: does a model trained on 27 events from many countries
do better on Sanghar, Khipro and Houston than one trained on three Sindh AOIs? Kuro
Siwo labels are open water and flood from its own annotators, so Sanghar's
"flood-affected land" label definition will still differ; that is part of the test.

Format differences to handle in the loader:

| | Kuro Siwo GRD | This repo |
|---|---|---|
| Pixel size | 10 m, 224 x 224 tiles | 20 m change grid |
| Values | linear power, float32 (1, 224, 224) per band; rare outliers > 2000 (confirmed) | dB |
| Pre-flood | two images (`sec1`, `sec2`) | one reference pass |
| Labels | 0 no water, 1 permanent water, 2 flood; `valid_mask` | EMS flood 0/1, permanent water excluded via hydrography |
| Extras | DEM per tile | none yet (HAND/DEM is on the to-do list) |

## Phase 0: spike

### 0a. Inspect two shards (desktop)

```bash
df -h ~                                   # ~6 GB needed now, ~170 GB for phase 1
mkdir -p ~/data/kurosiwo && cd ~/data/kurosiwo
# filenames are positional; --include takes one pattern and is ignored when names are given
uvx --from huggingface_hub hf download orion-ai-lab/Kuro-Siwo-Webdataset \
    train_GRD/shard-00004.tar test_GRD/shard-00011.tar --repo-type dataset --local-dir .
cd ~/devl/sar-flood-pipeline
.venv/bin/sarflood kuro-inspect ~/data/kurosiwo/train_GRD/shard-00004.tar \
    --out data/kuro/inspect_train_00004.json --preview data/kuro/preview_train_00004.png
.venv/bin/sarflood kuro-inspect ~/data/kurosiwo/test_GRD/shard-00011.tar \
    --out data/kuro/inspect_test_00011.json --preview data/kuro/preview_test_00011.png
```

`kuro-inspect` streams the tar (no extraction) and reports fields and shapes, the
`info.json` keys, samples per event, valid fraction, class shares, and per-band
percentiles with a linear-vs-dB check.

### 0b. TerraMind smoke test (desktop GPU, separate venv)

```bash
python3 -m venv ~/venvs/terramind && source ~/venvs/terramind/bin/activate
pip install --upgrade pip && pip install "terratorch>=1.2.5"
cd ~/devl/sar-flood-pipeline
PYTHONPATH=src python scripts/terramind_smoke.py
PYTHONPATH=src python scripts/terramind_smoke.py --shard ~/data/kurosiwo/train_GRD/shard-00004.tar
deactivate
```

Expect the parameter count, logits of shape (8, 3, 224, 224), one train step's time
and peak GPU memory.

### 0c. GCP project (you run these; billing and account steps stay with you)

```bash
PROJECT=sarflood-geap-<suffix>            # globally unique
gcloud projects create $PROJECT
gcloud billing accounts list
gcloud billing projects link $PROJECT --billing-account=<ACCOUNT_ID>
gcloud config set project $PROJECT
gcloud services enable aiplatform.googleapis.com storage.googleapis.com \
    artifactregistry.googleapis.com cloudbuild.googleapis.com billingbudgets.googleapis.com
gcloud storage buckets create gs://$PROJECT-data --location=us-central1 \
    --uniform-bucket-level-access
gcloud billing budgets create --billing-account=<ACCOUNT_ID> --display-name=sarflood-geap \
    --budget-amount=50USD --threshold-rule=percent=0.5 --threshold-rule=percent=0.9
```

New projects may have no GPU quota for custom training. Check
**IAM & Admin → Quotas** for "Custom model training" GPUs (e.g. NVIDIA L4 or T4) in
`us-central1` and request 1 if it shows 0; approval can take a while, so request it now.
Storing ~170 GB in Standard storage costs a few dollars a month.

## Phase 0 results (2026-11-28/29)

| Check | Result |
|---|---|
| Format | 10 fields per tile, float32 `(1, 224, 224)`; backscatter is linear power (median VV -10 dB, VH -15.8 dB); rare outliers > 2000 |
| Labels | Flood polygons sit on strong post-minus-pre darkening; permanent water is dark on both dates with no change; some darkening is unlabelled (conservative, open-water labels) |
| Folders vs split | `train_GRD/shard-00004` and `test_GRD/shard-00011` are both event 1111013, a **test** event; 1024 tiles (by `grid_id`) are in both folders, 683 only in train_GRD, 466 only in test_GRD. The folders are not the split: index everything, dedupe by `grid_id`, split by `actid` |
| TerraMind | `terramind_v1_tiny` (12.3 M params) on the RTX 2080 (8 GB): logits (8, 3, 224, 224), 0.62 s per train step, 0.31 GiB peak, torch 2.15 + CUDA 13.2 |
| GCP | project `sarflood-geap-rm1`, billing, APIs, bucket `gs://sarflood-geap-rm1-data` (us-central1), $50 budget, ADC |

## Phase 1: index and loader

`kuro-index` reads only the tar headers and `info.json` members and records the byte
offset of every array, so training seeks directly to a tile (no extraction, no second
copy of the data). Rows carry `actid`, `grid_id`, `pflood`, `pwater` and the split.

```bash
cd ~/data/kurosiwo
uvx --from huggingface_hub hf download orion-ai-lab/Kuro-Siwo-Webdataset \
    --repo-type dataset --include "train_GRD/*" --local-dir .        # ~47 GB
cd ~/devl/sar-flood-pipeline
.venv/bin/sarflood kuro-index ~/data/kurosiwo --out data/kuro/index.jsonl.gz
.venv/bin/sarflood kuro-stats --split train --n 500
```

Model inputs (`kuro.model_inputs`): post VV/VH, pre VV/VH (mean of the two pre-flood
images in linear power), and the two post-minus-pre changes, in dB, clipped and
standardized; target 0/1/2 with invalid pixels = -1. No DEM, so the same six channels
can be built for our Sindh and Houston AOIs.
