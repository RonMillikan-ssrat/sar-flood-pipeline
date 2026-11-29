import io
import json
import tarfile

import numpy as np

from sarflood import kuro


def _add(tf, name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _npy(a) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def make_shard(path, n=3, size=16):
    rng = np.random.default_rng(0)
    with tarfile.open(path, "w") as tf:
        for i in range(n):
            key = f"grd/s{i:03d}"
            for b in kuro.BANDS:
                _add(tf, f"{key}.{b}.npy", _npy(rng.uniform(0.01, 0.2, (1, size, size)).astype("f4")))
            mask = np.zeros((size, size), "f4")
            if i > 0:
                mask[:4] = 2
                mask[4:6] = 1
            _add(tf, f"{key}.mask.npy", _npy(mask[None]))
            valid = np.ones((size, size), "f4")
            valid[-1] = 0
            _add(tf, f"{key}.valid_mask.npy", _npy(valid[None]))
            _add(tf, f"{key}.info.json", json.dumps({"actid": 100 + (i % 2), "aoiid": 1}).encode())
    return path


def test_split_key():
    assert kuro.split_key("train/ab12.flood_vv.npy") == ("train/ab12", "flood_vv.npy")
    assert kuro.split_key("ab12.info.json") == ("ab12", "info.json")


def test_iter_samples_groups_fields_and_limits(tmp_path):
    shard = make_shard(tmp_path / "s.tar")
    samples = list(kuro.iter_samples(shard))
    assert len(samples) == 3
    assert set(samples[0]) >= {"__key__", "flood_vv", "mask", "info"}
    assert samples[1]["info"]["actid"] == 101
    assert samples[0]["flood_vv"].shape == (16, 16)   # (1, H, W) on disk
    assert len(list(kuro.iter_samples(shard, limit=2))) == 2


def test_summarize_counts_classes_on_valid_pixels(tmp_path):
    d = kuro.summarize(make_shard(tmp_path / "s.tar"), stride=1).as_dict()
    assert d["n_samples"] == 3 and d["events"] == {"100": 2, "101": 1}
    assert d["valid_fraction"] == 15 / 16
    # tiles 1 and 2: 4 flood rows + 2 permanent-water rows of 16 px, of 15 valid rows each
    assert abs(d["class_share_valid"]["flood"] - (2 * 4 * 16) / (3 * 15 * 16)) < 1e-9
    assert d["tiles_with_flood"] == 2
    assert d["bands"]["flood_vv"]["looks_linear"] is True
    assert d["info_keys"] == ["actid", "aoiid"]


def test_preview_writes_png(tmp_path):
    out = kuro.preview(make_shard(tmp_path / "s.tar"), tmp_path / "p.png", n=2)
    assert out.stat().st_size > 0


def _shard_with(path, keys_grids, actid, seed=0, size=16):
    """Shard whose samples have given (key, grid_id) pairs; values depend on grid_id only,
    so the same grid_id in two shards holds identical data."""
    with tarfile.open(path, "w") as tf:
        for key, gid in keys_grids:
            rng = np.random.default_rng(abs(hash(gid)) % 2**32)
            for b in kuro.BANDS:
                _add(tf, f"{key}.{b}.npy",
                     _npy(rng.uniform(0.01, 0.2, (1, size, size)).astype("f4")))
            mask = np.zeros((1, size, size), "f4")
            mask[0, :3] = 2
            _add(tf, f"{key}.mask.npy", _npy(mask))
            _add(tf, f"{key}.valid_mask.npy", _npy(np.ones((1, size, size), "f4")))
            _add(tf, f"{key}.info.json",
                 json.dumps({"actid": actid, "aoiid": 1, "grid_id": gid, "pflood": 18.75,
                             "pwater": 0.0, "pcovered": 100.0}).encode())
    return path


def test_index_dedupe_and_random_access(tmp_path):
    tr = tmp_path / "train_GRD"
    te = tmp_path / "test_GRD"
    tr.mkdir()
    te.mkdir()
    a = _shard_with(tr / "shard-00000.tar", [("000000", "g1"), ("000001", "g2")], 1111013)
    b = _shard_with(te / "shard-00000.tar", [("000000", "g2"), ("000001", "g3")], 1111013)
    c = _shard_with(tr / "shard-00001.tar", [("000000", "g9")], 130)
    rows = kuro.index_shard(a) + kuro.index_shard(c) + kuro.index_shard(b)
    assert len(rows) == 5 and all(r["complete"] for r in rows)
    kept, dropped = kuro.dedupe(rows)
    assert dropped == 1 and [r["grid_id"] for r in kept] == ["g1", "g2", "g9", "g3"]
    assert {r["grid_id"]: r["split"] for r in kept} == {
        "g1": "test", "g2": "test", "g3": "test", "g9": "train"}

    # random access by offset returns exactly what streaming returns
    streamed = {s["info"]["grid_id"]: s for s in kuro.iter_samples(b)}
    row_g3 = next(r for r in kept if r["grid_id"] == "g3")
    arr = kuro.read_arrays(row_g3)
    assert np.array_equal(arr["flood_vv"], streamed["g3"]["flood_vv"])

    path = kuro.write_index(kept, tmp_path / "idx.jsonl.gz")
    back = kuro.read_index(path)
    assert back[3]["offsets"]["mask"] == [*row_g3["offsets"]["mask"]]

    rep = kuro.index_report(back)
    assert rep["splits"]["test"] == {"events": 1, "tiles": 3}
    assert rep["events"]["1111013"]["folders"] == {"train_GRD": 2, "test_GRD": 1}
    assert "1111013" not in rep["events_missing_from_index"]["test"].split()
    assert rep["events_missing_from_index"]["val"] != "none"


def test_model_inputs_and_dataset(tmp_path):
    tr = tmp_path / "train_GRD"
    tr.mkdir()
    sh = _shard_with(tr / "shard-00000.tar", [("000000", "g1"), ("000001", "g2")], 130)
    rows = kuro.index_shard(sh)
    ds = kuro.KuroTiles(kuro.split_rows(rows, "train"))
    assert len(ds) == 2
    x, y = ds[1]
    assert x.shape == (6, 16, 16) and x.dtype == np.float32
    assert y.shape == (16, 16) and set(np.unique(y)) <= {0, 2}

    raw, _ = kuro.model_inputs(kuro.read_arrays(rows[0]), standardize=False)
    a = kuro.read_arrays(rows[0])
    np.testing.assert_allclose(raw[0], kuro.to_db(a["flood_vv"]), rtol=1e-6)
    np.testing.assert_allclose(raw[4], raw[0] - raw[2], rtol=1e-5, atol=1e-5)

    a["valid_mask"][:2] = 0
    _, y2 = kuro.model_inputs(a)
    assert (y2[:2] == kuro.IGNORE).all()

    st = kuro.channel_stats(rows, n=2, stride=1)
    assert set(st) == set(kuro.CHANNELS)
