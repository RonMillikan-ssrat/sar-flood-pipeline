# Databricks lakehouse layer

Acquisition, SNAP terrain correction, change maps and EMS labels stay on the Ubuntu
box (Free Edition can't reach CDSE). Their products, one change/labels GeoTIFF pair
per AOI and event, land in a Unity Catalog Volume, and Databricks builds the
medallion tables from there:

| Layer | Table | Content |
|---|---|---|
| landing | `/Volumes/<catalog>/<schema>/raw/pairs/<aoi>/<stem>/` | change.tif, labels.tif, manifest.json (written last) |
| bronze | `<schema>.bronze_pairs` | one row per manifest; grid mismatches quarantined |
| silver | `<schema>.silver_pixels` | one row per scored pixel: `features.FEATURES`, y, frac (from `load_aoi`) |
| gold | `<schema>.gold_*` | pure/balanced LOAO training samples, per-AOI feature distributions |

## Phase 0: spike

```bash
uv add --optional databricks databricks-sdk     # once
databricks auth login --host https://<your-workspace>.cloud.databricks.com
databricks catalogs list                        # confirm the catalog name ("workspace"?)

uv build --wheel
python scripts/upload_to_volume.py --dry-run
python scripts/upload_to_volume.py --aoi sindh --wheel dist/sarflood-0.1.0-py3-none-any.whl

cd databricks
databricks bundle validate
databricks bundle deploy
databricks bundle run sarflood_phase0_spike
```

The run ends with a PASS/FAIL/INFO table. Its results decide whether silver
runs `load_aoi` on serverless (expected) or on Ubuntu with Parquet uploads
(fallback), and which `tracking.py` settings become configurable.

## Phase 1: medallion tables and the training loop

Spike results (2026-11-27) that shaped it: serverless (Python 3.12, Spark 4.2, aarch64,
16 GB) installs the wheel and runs `load_aoi` straight from the Volume (Houston: 12.8M
pixels in 12 s, 3.6 GB peak); CDSE token endpoint is blocked (acquisition stays local);
MLflow needs absolute experiment paths, no `file://` artifact locations, and a model
signature for the Unity Catalog registry; UC aliases work.

| Task | Notebook | Writes |
|---|---|---|
| bronze | `01_bronze.py` | `bronze_pairs`: one row per manifest, MERGE on (aoi, stem); bad pairs `status='quarantine'` with the reason |
| silver | `02_silver.py` | `silver_pixels` (partitioned by aoi): `load_aoi` -> one row per scored pixel; an AOI with unchanged checksums is skipped. Timings -> `silver_loads` |
| gold | `03_gold.py` | `gold_feature_stats` (per AOI/feature summaries); `gold_drift`: label-free PSI of every AOI vs the pooled training AOIs |
| train | `04_train.py` | LOAO from silver -> MLflow report -> final model in UC `pixel_flood` -> gated promotion -> holdout scores (`gold_holdout_scores`, `sarflood-holdout` experiment) |

`tracking.py` switches backends with `SARFLOOD_MLFLOW=databricks` (set by `04_train.py`);
locally nothing changes. Promotion semantics match Airflow: REJECTED is a normal
outcome, REFUSED (e.g. different `labels_version`) fails the job after the holdouts are
logged.

```bash
uv build --wheel && python scripts/upload_to_volume.py --wheel dist/sarflood-0.1.0-py3-none-any.whl
cd databricks
databricks bundle validate && databricks bundle deploy
databricks bundle run sarflood_write_benchmark      # once: parquet vs arrow on Houston
databricks bundle run sarflood_lakehouse
```

After the benchmark: `SELECT * FROM workspace.sarflood.silver_loads` compares the two
write paths; `DROP TABLE workspace.sarflood.silver_bench` removes the scratch table.
The spike's `spike_pixels` table and `spike_pixel_model` can be dropped too.

## Phase 1 results (2026-11-27, Free Edition serverless)

**Silver write path** (Houston, 12,798,441 rows, `silver_loads`):

| Method | Write | Rows/s |
|---|---|---|
| parquet: pyarrow -> Volume staging -> `spark.read.parquet` -> Delta | 25 s | 512k |
| arrow: chunked `spark.createDataFrame(pandas)` over Spark Connect | 183 s | 70k |

Parquet is the default. All six AOIs (19.7M rows) load in ~27 s and write in ~54 s;
small AOIs are dominated by a ~3.5 s fixed cost per write.

**Same results as the Ubuntu box.** Training from silver re-sorts rows into `load_aoi`
order, so the same pixels are sampled. Rule A on the holdouts matches the desktop to
the last digit (Sanghar 0.3792, Khipro 0.4822, Houston 0.2685: silver holds the same
pixels and labels). The `hgb_bal` model differs only through the library version
(serverless scikit-learn 1.7.2 vs 1.9.1 locally):

| | Databricks v3 (from silver) | Desktop v4 (from GeoTIFFs) |
|---|---|---|
| Gate (mean LOAO IoU, 300 local labels) | 0.7689 | 0.7686 |
| Holdout IoU Sanghar / Khipro / Houston | 0.340 / 0.511 / 0.278 | 0.337 / 0.510 / 0.278 |
| Houston AUC / AP | 0.910 / 0.330 | 0.910 / 0.327 |

**Label-free drift** (PSI vs the pooled training AOIs, first run):

| AOI | Role | Max PSI | Mean PSI | Features >= 0.25 | Model AUC |
|---|---|---|---|---|---|
| Shikarpur | train | 0.047 | 0.016 | 0 | |
| Larkana | train | 0.051 | 0.023 | 0 | |
| Jacobabad | train | 0.106 | 0.045 | 0 | |
| Sanghar | holdout | 1.314 | 0.466 | 6 | 0.815 |
| Khipro | holdout | 1.904 | 0.887 | 9 | 0.907 |
| Houston | holdout | 3.304 | 1.559 | 9 | 0.910 (AP 0.330) |

Drift separates training from holdout AOIs cleanly and ranks the holdouts in the order
of their shifts (same track < new track < new continent). It does **not** predict where
the model fails: Sanghar drifts least yet ranks worst, because its failure is label
definition (EMS mapped flood-affected land, not open water), which input statistics
cannot see. Covariate drift and label/concept shift need separate monitors; the
second needs labelled holdouts.

The first version's PSI also moved with the flood share (Khipro is 18% flooded vs ~60%
in training, and flood and dry pixels differ strongly). `gold_drift` therefore now
reports, per feature, `psi_all` (label-free), `group` (`landscape` = reference-pass
features, unaffected by the flood share) and `psi_dry` (dry pixels only).

**Idempotency.** A serverless task retry re-ran the train notebook and registered two
versions for one run. Final fits now carry a `fit_key` tag (report SHA-256, method,
sample size, seed); a retry finds the version instead of registering it again, and
`gold_holdout_scores` replaces a version's rows rather than appending duplicates.
