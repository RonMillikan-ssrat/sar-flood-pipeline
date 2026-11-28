"""TerraMind smoke test: can we build, run and back-propagate a TerraMind segmentation
model on Sentinel-1 GRD tiles on this machine?

Run it in its own venv: TerraTorch pins torch/lightning versions that should not leak
into the sarflood venv.

    python3 -m venv ~/venvs/terramind && source ~/venvs/terramind/bin/activate
    pip install --upgrade pip && pip install "terratorch>=1.2.5"
    python scripts/terramind_smoke.py                      # random input
    python scripts/terramind_smoke.py --shard KURO/train_GRD/shard-00004.tar   # real tiles

Model construction follows IBM's terramind_v1_*_sen1floods11 example (EncoderDecoderFactory,
UNetDecoder), with S1GRD as the only modality. S1GRD normalization uses TerraMind's
pre-training statistics in dB (means [-12.599, -20.293], stds [5.195, 5.890]).
Output: 3 classes, as in Kuro Siwo's mask (0 no water, 1 permanent water, 2 flood).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

S1_MEAN = np.array([-12.599, -20.293], np.float32)[:, None, None]
S1_STD = np.array([5.195, 5.890], np.float32)[:, None, None]


def kuro_batch(shard: str, n: int):
    """Post-flood VV/VH in dB, standardized; masks with invalid pixels set to -1."""
    from sarflood.kuro import iter_samples, to_db

    xs, ys = [], []
    for smp in iter_samples(shard, limit=n):
        x = np.stack([to_db(smp["flood_vv"]), to_db(smp["flood_vh"])])
        xs.append((x - S1_MEAN) / S1_STD)
        y = np.asarray(smp["mask"]).astype(np.int64)
        y[np.asarray(smp["valid_mask"]) < 0.5] = -1
        ys.append(y)
    return np.stack(xs).astype(np.float32), np.stack(ys)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="tiny", choices=["tiny", "small", "base"])
    p.add_argument("--shard", help="Kuro Siwo GRD shard; default: random input")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()

    import terratorch  # noqa: F401  (registers TerraMind backbones)
    import torch
    from terratorch.tasks import SemanticSegmentationTask

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, device {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    indices = [2, 5, 8, 11]   # tiny/small/base, per the IBM example config
    task = SemanticSegmentationTask(
        model_factory="EncoderDecoderFactory",
        model_args={
            "backbone": f"terramind_v1_{a.size}",
            "backbone_pretrained": True,
            "backbone_modalities": ["S1GRD"],
            "necks": [{"name": "SelectIndices", "indices": indices},
                      {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                      {"name": "LearnedInterpolateToPyramidal"}],
            "decoder": "UNetDecoder",
            "decoder_channels": [512, 256, 128, 64],
            "num_classes": 3,
        },
        loss="ce", ignore_index=-1,
    )
    model = task.model.to(dev)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"terramind_v1_{a.size}: {n_par / 1e6:.1f} M parameters")

    if a.shard:
        x, y = kuro_batch(a.shard, a.batch)
    else:
        x = np.random.default_rng(0).standard_normal((a.batch, 2, 224, 224)).astype(np.float32)
        y = np.random.default_rng(1).integers(0, 3, (a.batch, 224, 224))
    xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1)
    t0 = time.time()
    with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16):
        out = model({"S1GRD": xt}).output
        loss = loss_fn(out.float(), yt)
    loss.backward()
    opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
        mem = torch.cuda.max_memory_allocated() / 2**30
    else:
        mem = float("nan")
    print(f"input {tuple(xt.shape)} -> logits {tuple(out.shape)}; loss {loss.item():.4f}; "
          f"one train step {time.time() - t0:.2f} s; peak GPU memory {mem:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
