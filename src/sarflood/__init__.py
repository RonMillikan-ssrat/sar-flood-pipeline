"""SAR flood mapping pipeline: Sentinel-1 ingest, training, and domain-shift monitoring."""

import re

__version__ = "0.1.0"


def _hash_sources(items) -> str:
    """12-hex digest over (basename, bytes) of the package's .py files, sorted by name."""
    import hashlib

    h = hashlib.sha256()
    for name, data in sorted(items):
        h.update(name.encode() + b"\0" + data + b"\0")
    return h.hexdigest()[:12]


def source_hash() -> str:
    """Digest of the installed package's source. Compare with wheel_source_hash() of the
    wheel you uploaded to confirm which code a remote job actually ran."""
    from pathlib import Path

    return _hash_sources((f.name, f.read_bytes()) for f in Path(__file__).parent.glob("*.py"))


def wheel_source_hash(wheel) -> str:
    """source_hash() computed from a built wheel without installing it."""
    import zipfile

    with zipfile.ZipFile(wheel) as z:
        return _hash_sources((n.split("/", 1)[1], z.read(n)) for n in z.namelist()
                             if re.fullmatch(r"sarflood/[^/]+\.py", n))
