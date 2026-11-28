# Databricks notebook source
# MAGIC %md
# MAGIC # Gold: feature distributions and label-free drift
# MAGIC
# MAGIC * `gold_feature_stats`: per AOI and feature, count, mean, std, p01/p50/p99, and the
# MAGIC   AOI's flood share.
# MAGIC * `gold_drift`: population stability index (PSI) of each feature for each AOI against
# MAGIC   the pooled training AOIs. Conventional reading: < 0.10 stable, 0.10-0.25 moderate,
# MAGIC   >= 0.25 major shift. Training AOIs are scored too, as a within-region baseline.
# MAGIC   * `psi_all` uses **no labels**, so it can flag a new scene before anyone labels it.
# MAGIC     On event features it also moves with the flood share (flood and dry pixels differ),
# MAGIC     so a scene that is simply less flooded looks drifted.
# MAGIC   * `group = 'landscape'` (reference-pass `ref_vv`, `ref_vh`): the ground before the
# MAGIC     flood, untouched by flood share. Label-free landscape/geometry shift.
# MAGIC   * `psi_dry`: dry pixels only (needs labels), the event features without the
# MAGIC     flood-share effect.
# MAGIC
# MAGIC   Drift measures covariate shift (the inputs changed). It cannot see label or concept
# MAGIC   shift (what "flood" means changed, as at Sanghar): that needs labelled holdouts.

# COMMAND ----------

# MAGIC %pip install "sarflood[tracking] @ file:///Volumes/workspace/sarflood/raw/wheels/sarflood-0.1.0-py3-none-any.whl"

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import sarflood

print("sarflood", sarflood.__version__, "source", sarflood.source_hash(),
      "(should match the hash upload_to_volume.py printed)")

# COMMAND ----------

import json

import pandas as pd
from pyspark.sql import functions as F

from sarflood.features import FEATURES
from sarflood.lakehouse import drift_rows

for k, v in {"catalog": "workspace", "schema": "sarflood", "train_aois":
             "larkana,shikarpur,jacobabad", "sample_rows": "300000", "seed": "0"}.items():
    dbutils.widgets.text(k, v)  # noqa: F821
W = {k: dbutils.widgets.get(k) for k in  # noqa: F821
     ("catalog", "schema", "train_aois", "sample_rows", "seed")}
CS = f"{W['catalog']}.{W['schema']}"
SILVER = spark.table(f"{CS}.silver_pixels")  # noqa: F821
TRAIN = [a.strip() for a in W["train_aois"].split(",") if a.strip()]
N, SEED = int(W["sample_rows"]), int(W["seed"])

# COMMAND ----------

aggs = [F.count("*").alias("n"), F.avg(F.col("y").cast("double")).alias("flood_share")]
for f in FEATURES:
    aggs += [F.avg(f).alias(f"{f}__mean"), F.stddev(f).alias(f"{f}__std"),
             F.percentile_approx(f, [0.01, 0.5, 0.99], 10000).alias(f"{f}__q")]
wide = SILVER.groupBy("aoi", "labels_version").agg(*aggs).toPandas()
stats = pd.DataFrame([
    {"aoi": r["aoi"], "labels_version": r["labels_version"], "feature": f, "n": int(r["n"]),
     "flood_share": float(r["flood_share"]), "mean": float(r[f"{f}__mean"]),
     "std": float(r[f"{f}__std"]), "p01": float(r[f"{f}__q"][0]),
     "p50": float(r[f"{f}__q"][1]), "p99": float(r[f"{f}__q"][2])}
    for _, r in wide.iterrows() for f in FEATURES])
(spark.createDataFrame(stats).write.format("delta").mode("overwrite")  # noqa: F821
 .option("overwriteSchema", "true").saveAsTable(f"{CS}.gold_feature_stats"))

# COMMAND ----------


def sample(aois: list[str]) -> pd.DataFrame:
    sub = SILVER.where(F.col("aoi").isin(aois))
    n = sub.count()
    frac = min(1.0, N / max(n, 1))
    return (sub.sample(withReplacement=False, fraction=frac, seed=SEED)
            .select(*FEATURES, "y").toPandas())


ref = sample(TRAIN)
drift = []
for aoi in sorted(wide["aoi"]):
    drift += drift_rows(ref, sample([aoi]), FEATURES, aoi, "train" if aoi in TRAIN else "holdout")
drift = pd.DataFrame(drift)
(spark.createDataFrame(drift).write.format("delta").mode("overwrite")  # noqa: F821
 .option("overwriteSchema", "true").saveAsTable(f"{CS}.gold_drift"))

# COMMAND ----------


def worst(group: str, col: str):
    sub = drift[drift["group"] == group]
    return sub.groupby("aoi")[col].max().rename(f"{group}_{col}_max")


by_aoi = pd.concat([drift.groupby("aoi")["role"].first(), worst("landscape", "psi_all"),
                    worst("event", "psi_all"), worst("event", "psi_dry")], axis=1)
by_aoi = by_aoi.reset_index().sort_values("event_psi_dry_max")
print(by_aoi.round(3).to_string(index=False))
print()
print(drift.pivot(index="feature", columns="aoi", values="psi_dry").round(3).to_string())
dbutils.notebook.exit(json.dumps(by_aoi.round(4).to_dict(orient="records")))  # noqa: F821
