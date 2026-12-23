"""Shared test fixtures and configuration.

The CI-friendly default runs the "mini" suite: 12 structures in
`tests/assets/test_mini.xyz` against every checkpoint in `MINI_RELEASES`.

Converted checkpoints are gitignored build artifacts — run
`tox -e fetch-checkpoints` to rebuild them from the upstream `.ckpt` files.
Only the reference `.npz` predictions are tracked.

The extended suite covers the full `test_s` / `test_m` / `test_l` datasets
and (optionally) `pet-mad-s`. Extended assets are gitignored too; populate
them locally with `petjax-convert` (for the pet-mad-s checkpoint) and
`tests/generate_references.py` (for the larger reference prediction files).
Opt in with `pytest --run-extended`; extended tests that cannot find their
inputs skip individually.
"""

import os
from pathlib import Path

import pytest

# Enough CPU devices for the shard_map tests. XLA reads this at backend init,
# so it must be set before any test module imports jax -- conftest is imported
# first, which makes this the one place it can live.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

ASSETS = Path(__file__).parent / "assets"


def pytest_addoption(parser):
    parser.addoption(
        "--run-extended",
        action="store_true",
        default=False,
        help="Run the extended test suite (full test_s/m/l + pet-mad-s).",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "extended: mark a test as part of the extended local-only suite",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-extended"):
        return
    skip_extended = pytest.mark.skip(reason="extended suite (pass --run-extended)")
    for item in items:
        if "extended" in item.keywords:
            item.add_marker(skip_extended)


@pytest.fixture(scope="session", autouse=True)
def highest_matmul_precision():
    """Every ``UPETCalculator`` built in the tests defaults to
    ``matmul_precision="highest"``, unless the test passes its own value.

    The calculator's default, "high", lets NVIDIA GPUs run fp32 matmuls in
    TF32, and those errors exceed the test tolerances."""
    from petjax.calculator import UPETCalculator

    original_init = UPETCalculator.__init__

    def init_with_highest(self, *args, **kwargs):
        kwargs.setdefault("matmul_precision", "highest")
        original_init(self, *args, **kwargs)

    UPETCalculator.__init__ = init_with_highest
    yield
    UPETCalculator.__init__ = original_init


@pytest.fixture(scope="session")
def assets_dir():
    return ASSETS


@pytest.fixture(scope="session")
def mini_xyz():
    path = ASSETS / "test_mini.xyz"
    if not path.exists():
        pytest.skip("tests/assets/test_mini.xyz is missing")
    return path


# Releases the mini suite runs against, with the dataset each one is scored
# on. Two PET-MAD checkpoints, because v1.6 renamed the direct-force readout
# target (`non_conservative_forces` -> `non_conservative_force`) without
# bumping the checkpoint version, so only a real checkpoint of each spelling
# pins that the converter handles both; the v1.5 assets keep the unversioned
# `pet-mad-xs` name that the extended suite's local-only prediction files are
# also named after. PET-MAD v2 covers the container checkpoint layout and the
# smooth attention cutoff. PET-OMol-S is charge/spin conditioned and runs on
# the mini set with a (charge, multiplicity) pair stamped on every frame.
MINI_RELEASES = (
    ("pet-mad-xs", "test_mini"),
    ("pet-mad-xs-v1.6", "test_mini"),
    ("pet-mad-xs-v2.0", "test_mini"),
    ("pet-omol-s", "test_mini_conditioned"),
)


@pytest.fixture(scope="session", params=MINI_RELEASES, ids=[r[0] for r in MINI_RELEASES])
def mini_release(request):
    """(checkpoint dir, dataset, conservative reference, direct reference)."""
    name, dataset = request.param
    checkpoint = ASSETS / "checkpoints" / name
    structures = ASSETS / f"{dataset}.xyz"
    conservative = ASSETS / "predictions" / f"{dataset}_{name}.npz"
    direct = ASSETS / "predictions" / f"{dataset}_{name}_direct.npz"
    missing = [
        path.name
        for path in (checkpoint / "model.msgpack", structures, conservative, direct)
        if not path.exists()
    ]
    if missing:
        pytest.skip(f"mini assets for {name} missing: {', '.join(missing)}")
    return checkpoint, structures, conservative, direct


@pytest.fixture(scope="session")
def pet_mad_xs_checkpoint():
    path = ASSETS / "checkpoints" / "pet-mad-xs"
    if not (path / "model.msgpack").exists():
        pytest.skip(
            "pet-mad-xs (v1.5) checkpoint missing — run "
            "`petjax-convert pet-mad-xs --version 1.5.0`"
        )
    return path


@pytest.fixture(scope="session")
def pet_omat_xs_checkpoint():
    path = ASSETS / "checkpoints" / "pet-omat-xs"
    if not (path / "model.msgpack").exists():
        pytest.skip(
            "pet-omat-xs checkpoint missing — run `tox -e fetch-checkpoints` or "
            "`petjax-convert pet-omat-xs-v1.0.0`"
        )
    return path


@pytest.fixture(scope="session")
def pet_mad_s_checkpoint():
    path = ASSETS / "checkpoints" / "pet-mad-s"
    if not (path / "model.msgpack").exists():
        pytest.skip(
            "pet-mad-s checkpoint missing (run `petjax-convert pet-mad-s --version 1.5.0`)"
        )
    return path
