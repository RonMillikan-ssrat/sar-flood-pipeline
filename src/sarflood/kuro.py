"""Kuro Siwo GRD (webdataset shards) reader and inspector.

Kuro Siwo (Bountos et al., NeurIPS 2024 Datasets & Benchmarks, CC BY) is a manually
annotated Sentinel-1 flood dataset: 43 events, 224x224 tiles at 10 m, each with a
post-flood image, two pre-flood images and a DEM. The labelled GRD webdataset on
Hugging Face (orion-ai-lab/Kuro-Siwo-Webdataset) is ~47 GB train + ~123 GB test, as
~10.9 GB tar shards. Per sample (files share a key prefix):

    flood_vv.npy  flood_vh.npy    post-flood
    sec1_vv.npy   sec1_vh.npy     first pre-flood
    sec2_vv.npy   sec2_vh.npy     second pre-flood
    dem.npy
    mask.npy                      0 no water, 1 permanent water, 2 flood
    valid_mask.npy                1 valid, 0 invalid
    info.json                     metadata: actid, aoiid, flood_date, geom (EPSG:3857
                                  tile polygon), grid_id, pflood, pwater, pcovered, ...

Every .npy is float32 of shape (1, 224, 224); backscatter is linear power (median VV
~0.10, about -10 dB) with rare very bright outliers (max > 2000), so convert to dB and
clip before use. Confirmed on test_GRD/shard-00011 (2026-11-28).

This module streams a shard without extracting it (tarfile "r|" mode reads members in
order, so memory holds one sample at a time) and summarizes what is inside: the spike
step before any training code depends on the format.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BANDS = ("flood_vv", "flood_vh", "sec1_vv", "sec1_vh", "sec2_vv", "sec2_vh", "dem")
MASK_CLASSES = {0: "no_water", 1: "permanent_water", 2: "flood"}
DB_FLOOR = 1e-6   # linear power floor before 10*log10


def split_key(member_name: str) -> tuple[str, str]:
    """Webdataset convention: key = dir + basename up to the first dot; rest = field.
    'train/ab12.flood_vv.npy' -> ('train/ab12', 'flood_vv.npy')."""
    head, _, base = member_name.rpartition("/")
    stem, _, ext = base.partition(".")
    return (f"{head}/{stem}" if head else stem), ext


def _decode(fieldname: str, data: bytes):
    if fieldname.endswith(".npy"):
        a = np.load(io.BytesIO(data), allow_pickle=False)
        # Kuro Siwo stores every array as (1, 224, 224): drop the band axis.
        return a[0] if a.ndim == 3 and a.shape[0] == 1 else a
    if fieldname.endswith(".json"):
        return json.loads(data)
    return data


def iter_samples(shard: str | Path, limit: int | None = None) -> Iterator[dict]:
    """Yield {'__key__': key, '<field without extension>': value, ...} per sample.
    Assumes a sample's files are contiguous in the tar (true for webdataset writers)."""
    cur_key, cur, n = None, {}, 0
    with tarfile.open(shard, "r|*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, fieldname = split_key(m.name)
            if cur_key is not None and key != cur_key:
                yield cur
                n += 1
                if limit is not None and n >= limit:
                    return
                cur = {}
            cur_key = key
            cur["__key__"] = key
            cur[fieldname.rsplit(".", 1)[0]] = _decode(fieldname, tf.extractfile(m).read())
    if cur and (limit is None or n < limit):
        yield cur


def to_db(x: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x.astype(np.float32), DB_FLOOR))


def event_id(info: dict) -> str:
    """Activation id ('actid' in Kuro Siwo's loader), else a placeholder."""
    for k in ("actid", "activation", "act_id"):
        if k in info:
            return str(info[k])
    return "unknown"


@dataclass
class ShardSummary:
    n_samples: int = 0
    fields: Counter = field(default_factory=Counter)
    shapes: dict = field(default_factory=dict)
    info_keys: list = field(default_factory=list)
    info_example: dict = field(default_factory=dict)
    per_event: Counter = field(default_factory=Counter)
    class_pixels: Counter = field(default_factory=Counter)      # valid pixels only
    event_class_pixels: dict = field(default_factory=lambda: defaultdict(Counter))
    valid_pixels: int = 0
    total_pixels: int = 0
    tiles_with_flood: int = 0
    band_values: dict = field(default_factory=lambda: defaultdict(list))

    def as_dict(self) -> dict:
        n_valid = max(self.valid_pixels, 1)
        bands = {}
        for b, chunks in self.band_values.items():
            v = np.concatenate(chunks) if chunks else np.array([], np.float32)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            row = {"p01": float(np.percentile(v, 1)), "p50": float(np.median(v)),
                   "p99": float(np.percentile(v, 99)), "min": float(v.min()),
                   "max": float(v.max()), "frac_negative": float((v < 0).mean())}
            if b != "dem":
                pos = v[v > 0]
                row["looks_linear"] = bool(row["frac_negative"] < 0.01 and row["p99"] < 10)
                if pos.size:
                    row["p50_db_if_linear"] = float(np.median(to_db(pos)))
            bands[b] = row
        return {
            "n_samples": self.n_samples,
            "fields": dict(self.fields),
            "shapes": self.shapes,
            "info_keys": self.info_keys,
            "info_example": self.info_example,
            "events": dict(sorted(self.per_event.items())),
            "valid_fraction": self.valid_pixels / max(self.total_pixels, 1),
            "class_share_valid": {MASK_CLASSES.get(k, str(k)): v / n_valid
                                  for k, v in sorted(self.class_pixels.items())},
            "flood_share_by_event": {
                ev: c.get(2, 0) / max(sum(c.values()), 1)
                for ev, c in sorted(self.event_class_pixels.items())},
            "tiles_with_flood": self.tiles_with_flood,
            "bands": bands,
        }


def summarize(shard: str | Path, limit: int | None = None, stride: int = 8) -> ShardSummary:
    """One pass over a shard. Band statistics use every `stride`-th pixel per axis."""
    s = ShardSummary()
    for smp in iter_samples(shard, limit):
        s.n_samples += 1
        for k, v in smp.items():
            if k == "__key__":
                continue
            s.fields[k] += 1
            if isinstance(v, np.ndarray) and k not in s.shapes:
                s.shapes[k] = [list(v.shape), str(v.dtype)]
        info = smp.get("info", {}) if isinstance(smp.get("info"), dict) else {}
        if not s.info_keys and info:
            s.info_keys = sorted(info)
            s.info_example = {k: info[k] for k in s.info_keys
                              if isinstance(info[k], str | int | float | bool | None)}
        ev = event_id(info)
        s.per_event[ev] += 1
        mask, valid = smp.get("mask"), smp.get("valid_mask")
        if mask is not None:
            m = np.asarray(mask).astype(np.int64)
            vm = (np.asarray(valid) > 0.5) if valid is not None else np.ones(m.shape, bool)
            s.total_pixels += m.size
            s.valid_pixels += int(vm.sum())
            vals, cnts = np.unique(m[vm], return_counts=True)
            for a, c in zip(vals.tolist(), cnts.tolist(), strict=True):
                s.class_pixels[a] += c
                s.event_class_pixels[ev][a] += c
            s.tiles_with_flood += int(((m == 2) & vm).any())
        for b in BANDS:
            if b in smp:
                s.band_values[b].append(np.asarray(smp[b], np.float32)[::stride, ::stride].ravel())
    return s


def preview(shard: str | Path, out_png: str | Path, n: int = 6) -> Path:
    """Save a quick-look grid: post VV (dB), pre VV (dB), change, mask — for the first
    n tiles that contain flood."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for smp in iter_samples(shard):
        if "mask" in smp and (np.asarray(smp["mask"]) == 2).any():
            rows.append(smp)
            if len(rows) >= n:
                break
    if not rows:
        raise ValueError(f"no tile with flood pixels in {shard}")
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3 * len(rows)), squeeze=False)
    for r, smp in zip(axes, rows, strict=True):
        post, pre = to_db(smp["flood_vv"]), to_db(smp["sec1_vv"])
        for ax, img, title, kw in [
            (r[0], post, "post VV dB", {"cmap": "gray", "vmin": -25, "vmax": 0}),
            (r[1], pre, "pre (sec1) VV dB", {"cmap": "gray", "vmin": -25, "vmax": 0}),
            (r[2], post - pre, "post - pre dB", {"cmap": "RdBu", "vmin": -10, "vmax": 10}),
            (r[3], smp["mask"], "mask 0/1/2", {"cmap": "viridis", "vmin": 0, "vmax": 2}),
        ]:
            ax.imshow(img, **kw)
            ax.set_title(f"{title}\n{smp['__key__'][-24:]}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Phase 1: random-access index, event split, model inputs
# --------------------------------------------------------------------------------------

# Event split from Kuro Siwo's configs/train/data_config.json (Orion-AI-Lab/KuroSiwo).
# The Hugging Face folders train_GRD / test_GRD are NOT this split: event 1111013 (a test
# event) is in both, and 1024 of its tiles are in both folders. Split by actid only.
SPLITS = {
    "train": (130, 470, 555, 118, 174, 324, 421, 554, 427, 518, 502, 498, 497, 496, 492,
              147, 267, 273, 275, 417, 567, 1111011, 1111004, 1111009, 1111010, 1111006,
              1111005),
    "val": (514, 559, 279, 520, 437, 1111003, 1111008),
    "test": (321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013),
}
SPLIT_OF = {a: s for s, acts in SPLITS.items() for a in acts}
INFO_FIELDS = ("actid", "aoiid", "flood_date", "grid_id", "pflood", "pwater", "pcovered")
ARRAY_FIELDS = BANDS + ("mask", "valid_mask")


def index_shard(shard: str | Path) -> list[dict]:
    """One row per sample with the byte offset and size of every array in the tar, so a
    training loader can seek straight to a tile without extracting or re-scanning.
    Only the small info.json members are read; array data is skipped over (seek)."""
    shard = Path(shard)
    rows: dict[str, dict] = {}
    with tarfile.open(shard, "r:") as tf:   # uncompressed tar: headers + seeks only
        for m in tf:
            if not m.isfile():
                continue
            key, fieldname = split_key(m.name)
            row = rows.setdefault(key, {"shard": str(shard), "key": key, "offsets": {}})
            name = fieldname.rsplit(".", 1)[0]
            if fieldname.endswith(".json"):
                info = json.loads(tf.extractfile(m).read())
                for k in INFO_FIELDS:
                    row[k] = info.get(k)
            else:
                row["offsets"][name] = (m.offset_data, m.size)
    out = []
    for row in rows.values():
        row["split"] = SPLIT_OF.get(row.get("actid"), "unlisted")
        row["complete"] = all(f in row["offsets"] for f in ARRAY_FIELDS)
        out.append(row)
    return out


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Keep the first row per grid_id (pass train_GRD shards first). Returns rows, n_dropped."""
    seen, out = set(), []
    for r in rows:
        g = r.get("grid_id") or f"{r['shard']}:{r['key']}"
        if g in seen:
            continue
        seen.add(g)
        out.append(r)
    return out, len(rows) - len(out)


def write_index(rows: list[dict], path: str | Path) -> Path:
    import gzip

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def read_index(path: str | Path) -> list[dict]:
    import gzip

    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def read_arrays(row: dict, fields=ARRAY_FIELDS, fh=None) -> dict[str, np.ndarray]:
    """Read selected arrays of one indexed sample by seeking into its shard."""
    own = fh is None
    fh = fh or open(row["shard"], "rb")  # noqa: SIM115 (closed below when we own it)
    try:
        out = {}
        for f in fields:
            off, size = row["offsets"][f]
            fh.seek(off)
            out[f] = _decode(f + ".npy", fh.read(size))
        return out
    finally:
        if own:
            fh.close()


# Model inputs: post and pre-flood VV/VH in dB plus their change. Pre-flood is the mean
# of the two pre-flood images in linear power (less speckle and seasonal noise) before dB.
# The DEM is left out on purpose: our Sindh/Houston AOIs have no DEM channel yet, and the
# cross-dataset test needs identical inputs.
CHANNELS = ("post_vv", "post_vh", "pre_vv", "pre_vh", "d_vv", "d_vh")
DB_CLIP = (-30.0, 5.0)
DIFF_CLIP = (-15.0, 15.0)
# Provisional standardization: levels use TerraMind's S1GRD pre-training statistics (dB),
# so U-Net and TerraMind see the same scaling; change channels use 0 +/- 3 dB.
# `channel_stats` on training tiles checks these.
CH_MEAN = np.array([-12.599, -20.293, -12.599, -20.293, 0.0, 0.0], np.float32)[:, None, None]
CH_STD = np.array([5.195, 5.890, 5.195, 5.890, 3.0, 3.0], np.float32)[:, None, None]
IGNORE = -1


def model_inputs(a: dict[str, np.ndarray], standardize: bool = True):
    """Arrays of one sample -> (x [6, H, W] float32, y [H, W] int64 with invalid = -1)."""
    post_vv = np.clip(to_db(a["flood_vv"]), *DB_CLIP)
    post_vh = np.clip(to_db(a["flood_vh"]), *DB_CLIP)
    pre_vv = np.clip(to_db(0.5 * (a["sec1_vv"] + a["sec2_vv"])), *DB_CLIP)
    pre_vh = np.clip(to_db(0.5 * (a["sec1_vh"] + a["sec2_vh"])), *DB_CLIP)
    x = np.stack([post_vv, post_vh, pre_vv, pre_vh,
                  np.clip(post_vv - pre_vv, *DIFF_CLIP), np.clip(post_vh - pre_vh, *DIFF_CLIP)])
    if standardize:
        x = (x - CH_MEAN) / CH_STD
    y = np.asarray(a["mask"]).astype(np.int64)
    y[np.asarray(a["valid_mask"]) < 0.5] = IGNORE
    return x.astype(np.float32), y


def channel_stats(rows: list[dict], n: int = 500, seed: int = 0, stride: int = 4) -> dict:
    """Mean/std of the unstandardized channels on valid pixels of n random rows."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    vals = [[] for _ in CHANNELS]
    for i in pick:
        x, y = model_inputs(read_arrays(rows[i]), standardize=False)
        ok = (y != IGNORE)[::stride, ::stride]
        for c in range(len(CHANNELS)):
            vals[c].append(x[c, ::stride, ::stride][ok])
    out = {}
    for c, name in enumerate(CHANNELS):
        v = np.concatenate(vals[c])
        out[name] = {"mean": float(v.mean()), "std": float(v.std())}
    return out


class KuroTiles:
    """Map-style dataset over index rows; works with torch DataLoader (numpy arrays are
    collated to tensors) without importing torch here. File handles are opened lazily
    per process, so it is safe with forked DataLoader workers."""

    def __init__(self, rows: list[dict], standardize: bool = True):
        self.rows = [r for r in rows if r.get("complete", True)]
        self.standardize = standardize
        self._fh: dict = {}
        self._pid = None

    def __len__(self) -> int:
        return len(self.rows)

    def _handle(self, shard: str):
        import os

        if self._pid != os.getpid():
            self._fh, self._pid = {}, os.getpid()
        if shard not in self._fh:
            self._fh[shard] = open(shard, "rb")  # noqa: SIM115 (kept open per worker)
        return self._fh[shard]

    def __getitem__(self, i: int):
        r = self.rows[i]
        return model_inputs(read_arrays(r, fh=self._handle(r["shard"])), self.standardize)


def split_rows(rows: list[dict], split: str) -> list[dict]:
    return [r for r in rows if r["split"] == split and r.get("complete", True)]


def index_report(rows: list[dict]) -> dict:
    """Per-event and per-split counts of an index (after dedupe)."""
    by_event: dict = defaultdict(lambda: {"tiles": 0, "pflood_sum": 0.0, "flood_tiles": 0,
                                          "folders": Counter()})
    for r in rows:
        e = by_event[r.get("actid")]
        e["split"] = r["split"]
        e["tiles"] += 1
        e["pflood_sum"] += float(r.get("pflood") or 0.0)
        e["flood_tiles"] += int((r.get("pflood") or 0) > 0)
        e["folders"][Path(r["shard"]).parent.name] += 1
    events = {str(a): {"split": e["split"], "tiles": e["tiles"],
                       "flood_tiles": e["flood_tiles"],
                       "mean_pflood_pct": round(e["pflood_sum"] / e["tiles"], 2),
                       "folders": dict(e["folders"])}
              for a, e in sorted(by_event.items(), key=lambda kv: (str(kv[1]["split"]),
                                                                    str(kv[0])))}
    splits: dict = defaultdict(lambda: {"events": 0, "tiles": 0})
    for e in events.values():
        splits[e["split"]]["events"] += 1
        splits[e["split"]]["tiles"] += e["tiles"]
    present = {r.get("actid") for r in rows}
    missing = {s: " ".join(str(a) for a in sorted(set(acts) - present)) or "none"
               for s, acts in SPLITS.items()}
    return {"splits": dict(splits), "events_missing_from_index": missing,
            "incomplete_samples": sum(not r.get("complete", True) for r in rows),
            "events": events}
