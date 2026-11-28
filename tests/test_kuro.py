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
