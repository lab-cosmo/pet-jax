"""``petjax-convert`` console entry point.

Convert a metatrain PET ``.ckpt`` into pet-jax's ``model.msgpack`` +
``metadata.yaml`` layout. The source can be:

    * a PET-MAD shortcut (``pet-mad-xs``, ``pet-mad-s``, ``pet-mad-m``) — fetched from
      Hugging Face;
    * a full published model name from ``lab-cosmo/upet`` (e.g.
      ``pet-omat-xs-v1.0.0``) — fetched from Hugging Face;
    * a URL to a ``.ckpt`` file — downloaded then converted;
    * a local path to a ``.ckpt`` file — converted in place.

Idempotent: an existing ``model.msgpack`` in ``--out`` short-circuits the
conversion; the downloaded ``.ckpt`` (if any) is cached under ``--cache``.

The conversion needs ``torch`` + ``metatomic-torch`` + ``metatrain`` (declared
in the ``convert`` extra). Either ``pip install pet-jax[convert] metatrain``
or, for an ephemeral environment, run via uv:

    uv run --with metatrain --with metatomic-torch \\
        petjax-convert pet-mad-xs --out checkpoints/pet-mad-xs
"""

import argparse
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

# -- Hugging Face shortcuts (the publicly available checkpoints) --

HF_BASE = "https://huggingface.co/lab-cosmo/upet/resolve/main/models"

DEFAULT_PET_MAD_VERSION = "2.0.0"
PET_MAD_VARIANTS = ("pet-mad-xs", "pet-mad-s", "pet-mad-m")

# Full published model name, e.g. "pet-omat-xs-v1.0.0" — anything in the
# `models/` folder of lab-cosmo/upet.
_HF_MODEL_NAME = re.compile(r"pet-[a-z]+-[a-z]+-v[\d.]+")


def _pet_mad_url(variant, version):
    """Hugging Face URL for a PET-MAD checkpoint at the given release version,
    e.g. ``("pet-mad-xs", "1.6.0")`` → ``.../pet-mad-xs-v1.6.0.ckpt``."""
    return f"{HF_BASE}/{variant}-v{version}.ckpt"


def _resolve_source(source, pet_mad_version):
    """Map the user-supplied source to ``(kind, value)`` where ``kind`` is
    ``"shortcut"``, ``"url"``, or ``"path"``. ``pet_mad_version`` is consulted
    only for the PET-MAD shortcuts; full model names carry their own version."""
    if source in PET_MAD_VARIANTS:
        return "shortcut", _pet_mad_url(source, pet_mad_version)
    if _HF_MODEL_NAME.fullmatch(source):
        return "shortcut", f"{HF_BASE}/{source}.ckpt"
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in ("http", "https"):
        return "url", source
    return "path", Path(source)


def _download(url, dest):
    if dest.exists():
        print(f"[fetch] {dest.name} already cached, skipping download")
        return
    print(f"[fetch] downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        expected = r.headers.get("Content-Length")
        while chunk := r.read(1 << 20):
            f.write(chunk)
    # A connection cut short leaves a truncated zip that torch reports as a
    # "corrupted checkpoint"; catch it here, and leave no file behind that a
    # retry would take for the finished download.
    if expected is not None and tmp.stat().st_size != int(expected):
        size = tmp.stat().st_size
        tmp.unlink()
        raise OSError(f"download truncated: got {size} of {expected} bytes")
    tmp.rename(dest)
    print(f"[fetch] saved {dest}")


def convert_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="petjax-convert",
        description=(
            "Convert a metatrain PET .ckpt into pet-jax's Flax msgpack layout. "
            "SOURCE may be a PET-MAD shortcut (pet-mad-xs, pet-mad-s, pet-mad-m), a full "
            "published model name (e.g. pet-omat-xs-v1.0.0), an http(s) URL to "
            "a .ckpt, or a local path."
        ),
    )
    parser.add_argument(
        "source",
        help=(
            "pet-mad-xs / pet-mad-s / pet-mad-m, a full lab-cosmo/upet model name "
            "(pet-omat-xs-v1.0.0, ...), an http(s) URL, or a local .ckpt path"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: derived from the source's basename)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("checkpoints/.cache"),
        help="where to cache downloaded .ckpt files (ignored for local paths)",
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_PET_MAD_VERSION,
        help=(
            f"PET-MAD release version to fetch (default: {DEFAULT_PET_MAD_VERSION}). "
            "Only applies to the pet-mad-* shortcuts; ignored for URL "
            "or local-path sources. The checkpoint format itself is validated "
            "downstream in petjax.convert and will fail loudly on incompatible "
            "releases."
        ),
    )
    parser.add_argument(
        "--variant",
        default=None,
        help=(
            "target variant to convert, for checkpoints with several sets of "
            "readout heads (e.g. nsp for PET-MAD v2's energy/nsp). Default: "
            "the plain targets."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="convert even if the output already exists (after a converter change)",
    )
    args = parser.parse_args(argv)

    kind, value = _resolve_source(args.source, args.version)

    if kind == "path":
        ckpt = value
        default_out_name = ckpt.stem
        if not ckpt.exists():
            print(f"error: {ckpt} does not exist", file=sys.stderr)
            return 1
    else:
        url = value
        args.cache.mkdir(parents=True, exist_ok=True)
        ckpt_name = Path(urllib.parse.urlparse(url).path).name or "model.ckpt"
        ckpt = args.cache / ckpt_name
        default_out_name = args.source if kind == "shortcut" else Path(ckpt_name).stem
        try:
            _download(url, ckpt)
        except Exception as e:  # noqa: BLE001
            print(f"error: download failed: {e}", file=sys.stderr)
            return 1

    if args.variant is not None:
        default_out_name = f"{default_out_name}-{args.variant}"
    out_dir = args.out or Path(f"checkpoints/{default_out_name}")

    if (out_dir / "model.msgpack").exists() and not args.force:
        print(f"[convert] {out_dir}/model.msgpack already present, done (--force to redo)")
        return 0

    from .convert import convert_checkpoint

    convert_checkpoint(ckpt, out_dir, variant=args.variant)
    print(f"[done] pet-jax checkpoint at {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(convert_main())
