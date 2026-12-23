"""Convert metatrain PET ``.ckpt`` files to pet-jax's Flax msgpack layout.

Reads the Lightning-style ``.ckpt`` directly — no ``mtt export`` / TorchScript
intermediate. Accepts both layouts published on Hugging Face
(``lab-cosmo/upet``): bare PET checkpoints (the pet-omat / pet-omad / … lines)
and LLPR-wrapped ones (the PET-MAD releases; the wrapper state itself is never
read). Inner PET checkpoint versions 10 through 22 are supported; the
between-version differences (new hypers, the v13 scaler split, the v15
charge/spin conditioning, the v16 ``backend.`` state-dict prefix, the v17
container layout that moves scaler and composition model out of the PET state
dict) are absorbed here, mirroring metatrain's own upgrade rules. Older
checkpoints fail hard — run ``mtt upgrade``; newer ones fail hard until pet-jax
catches up.

A checkpoint can carry several variants of its targets, each with its own
readout heads, scales and composition shifts, named ``<target>/<variant>``
(PET-MAD v2 has ``energy/nsp`` next to ``energy``). One conversion takes one variant.

Not every upstream change is versioned: PET-MAD v1.6 renamed the direct-force
readout target from ``non_conservative_forces`` to ``non_conservative_force``
while leaving the checkpoint version alone (only v22 makes the singular the
rule). Readout weights are therefore scoped by head name, not by version, and
both spellings are accepted.

Writes:
    {output_dir}/model.msgpack    -- Flax parameter tree
    {output_dir}/metadata.yaml    -- config, shifts
"""

import numpy as np
import jax.numpy as jnp

import io
import re
import zipfile
from pathlib import Path

from marathon.io import write_msgpack, write_yaml

# -- accepted checkpoint versions --

OUTER_ARCH = "llpr"
OUTER_VERSIONS = (3, 4, 5, 6, 7, 8)  # all changes are to LLPR state, never read
INNER_ARCH = "pet"
INNER_MIN_VERSION = 10  # v9 and older imply the Cosine cutoff era — rejected anyway
INNER_MAX_VERSION = 22

# -- architecture knobs pet-jax hard-implements (must match the checkpoint) --

REQUIRED_HYPERS = {
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "transformer_type": "PreLN",
    "featurizer_type": "feedforward",
    "cutoff_function": "Bump",
    "zbl": False,
}

# Readout hypers of metatrain ckpt v20. Checkpoints from before have none of
# them, and the architecture these values describe.
REQUIRED_READOUT_HYPERS = {
    "head_type": "per_target",
    "num_head_layers": 2,
    "readout_type": None,
}

# -- subset of model_hypers pet-jax's UPET actually consumes --

CONFIG_KEYS = (
    "d_pet",
    "d_node",
    "d_head",
    "d_feedforward",
    "num_heads",
    "num_attention_layers",
    "num_gnn_layers",
    "cutoff",
    "cutoff_width",
    "num_neighbors_adaptive",
)


# -- public API --


def convert_checkpoint(ckpt_path, output_dir, variant=None):
    """Convert a metatrain ``.ckpt`` to pet-jax's ``model.msgpack`` + ``metadata.yaml``.

    ``variant`` picks the target variant to convert, e.g. ``"nsp"`` for the
    ``energy/nsp`` heads of PET-MAD v2; ``None`` takes the plain targets.
    """
    import metatomic.torch  # noqa: F401  (registers ModelMetadata ScriptObject)
    import torch

    ckpt_path = Path(ckpt_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {ckpt_path}...")
    ckpt = torch.load(str(ckpt_path), weights_only=False, map_location="cpu")

    pet_ckpt, buffers = _unwrap_pet_checkpoint(ckpt)
    state_dict = _strip_backend_prefix(pet_ckpt["best_model_state_dict"])
    state_dict = _select_variant(state_dict, variant)
    _check_single_readout(state_dict)
    meta = _extract_metadata(pet_ckpt, buffers, variant)

    if not meta["config"]["system_conditioning"]:
        # A checkpoint can carry conditioning weights it was told not to use
        # (upstream keeps them through hyper changes); the Flax model has no
        # slot for them, so drop rather than convert.
        state_dict = {
            k: v for k, v in state_dict.items() if not k.startswith("system_conditioning.")
        }

    flat = _convert_state_dict(state_dict)
    n_rows = meta["config"]["max_atomic_number"] + 1
    _scatter_species_embeddings(flat, meta["atomic_types"], n_rows)
    if meta["config"]["system_conditioning"]:
        _layout_conditioning_tables(flat, meta["config"]["max_charge"])

    # Scales live in the parameter tree, not metadata. force_scale is
    # per-species (scattered to Z rows); energy/stress scales are scalars.
    # Upstream keeps them in fp64, so they stay fp64 here (the loader casts
    # to the working dtype): rounding them to fp32 is the one thing that
    # kept fp64 predictions from matching metatrain beyond ~1e-7 eV/atom.
    rows = np.asarray([int(z) for z in meta["atomic_types"]])
    flat["energy_scale"] = np.array([meta["energy_scale"]], dtype=np.float64)
    if meta["force_scale"] is not None:
        force_scale = np.zeros(n_rows, dtype=np.float64)
        force_scale[rows] = meta["force_scale"]
        flat["force_scale"] = force_scale
    if meta["stress_scale"] is not None:
        flat["stress_scale"] = np.array([meta["stress_scale"]], dtype=np.float64)
    params = _unflatten(flat)

    write_msgpack(output_dir / "model.msgpack", params)
    metadata = {
        "config": meta["config"],
        "shifts": meta["shifts"],
    }
    if meta["num_neighbors_adaptive_range"] is not None:
        metadata["num_neighbors_adaptive_range"] = meta["num_neighbors_adaptive_range"]
    write_yaml(output_dir / "metadata.yaml", metadata)

    print(f"Saved to {output_dir}/")
    print(f"  config: {meta['config']}")
    print(f"  energy_scale: {meta['energy_scale']:.6f}")
    print(f"  num atomic types: {len(meta['atomic_types'])}")
    return params, metadata


def load_checkpoint(checkpoint_dir):
    """Load a pet-jax checkpoint (``model.msgpack`` + ``metadata.yaml``).

    Configs written before the adaptive-selection hypers existed are upgraded
    in place, mirroring metatrain's own checkpoint migration: absent
    ``adaptive_cutoff_method`` means "grid" (ckpt v11→v12 rule), absent
    ``cutoff_width_adaptive`` means the shared ``cutoff_width`` (v13→v14 rule).
    """
    from marathon.io import read_msgpack, read_yaml

    checkpoint_dir = Path(checkpoint_dir)
    params = read_msgpack(checkpoint_dir / "model.msgpack")
    metadata = read_yaml(checkpoint_dir / "metadata.yaml")
    config = metadata["config"]
    config.setdefault("adaptive_cutoff_method", "grid")
    config.setdefault("cutoff_width_adaptive", config["cutoff_width"])
    # Conditioning hypers arrived with metatrain ckpt v15; converted before
    # that, a model is unconditioned.
    config.setdefault("system_conditioning", False)
    config.setdefault("max_charge", 10)
    config.setdefault("max_spin_multiplicity", 10)
    config.setdefault("smooth_attention_cutoff", False)  # ckpt v18→v19 rule
    return params, metadata


def resolve_num_neighbors_adaptive(metadata, requested=None):
    """The adaptive-cutoff target to run with: the checkpoint's own, or
    ``requested`` in its place.

    A model trained with a range of targets (metatrain's
    ``variable_num_neighbors_adaptive``) only takes values within it. Without
    a recorded range any value is taken, at the caller's risk.
    """
    default = metadata["config"]["num_neighbors_adaptive"]
    if requested is None:
        return default
    trained_range = metadata.get("num_neighbors_adaptive_range")
    if trained_range is not None:
        low, high = trained_range
        if not low <= requested <= high:
            raise ValueError(
                f"num_neighbors_adaptive={requested} is outside [{low}, {high}], "
                f"the range this model was trained with (default {default})."
            )
    return requested


# -- ckpt unwrap + metadata extraction --


def _strip_backend_prefix(state_dict):
    """metatrain ckpt v16 moved the PET core under a ``backend.`` submodule;
    strip the prefix so one rename pipeline serves all versions. Scaler /
    additive-model keys were not moved, so metadata extraction is unaffected.

    v16 also aliases the conditioning module at the top level, so its tensors
    appear under both names; keep one copy, and refuse should they ever
    disagree."""
    import torch

    out = {}
    for key, value in state_dict.items():
        stripped = key.removeprefix("backend.")
        if stripped in out:
            same = (
                torch.equal(out[stripped], value)
                if isinstance(value, torch.Tensor)
                else out[stripped] == value
            )
            if not same:
                raise ValueError(
                    f"state-dict keys {key!r} and {stripped!r} collide with "
                    f"different values."
                )
            continue
        out[stripped] = value
    return out


def _unwrap_pet_checkpoint(ckpt):
    """Validate versions and return the inner PET checkpoint with the scaler
    and composition buffers that go with it, see `_legacy_buffers`.

    Up to PET v16 a checkpoint is the PET dict itself (bare PET, e.g. the
    pet-omat line) or has it nested inside the LLPR wrapper's dict (PET-MAD
    releases). From v17 on every such dict is the "core" of a container,
    which holds scaler and additive models as checkpoints of their own next
    to it. The LLPR wrapper's own state is never read."""
    arch = _core(ckpt).get("architecture_name")
    if arch == OUTER_ARCH:
        outer_ver = _core(ckpt).get("model_ckpt_version")
        if outer_ver not in OUTER_VERSIONS:
            raise ValueError(
                f"pet-jax accepts LLPR wrapper versions {OUTER_VERSIONS}; got "
                f"v{outer_ver}. Run `uv run --with metatrain mtt upgrade` on the "
                f".ckpt or fetch a newer release."
            )
        wrapped = _core(ckpt).get("wrapped_model_checkpoint")
        if not isinstance(wrapped, dict):
            raise ValueError(
                "missing 'wrapped_model_checkpoint' in outer ckpt — the LLPR "
                "wrapper is expected to carry the PET model nested inside."
            )
    elif arch == INNER_ARCH:
        wrapped = ckpt
    else:
        raise ValueError(
            f"pet-jax expects a PET checkpoint, bare ({INNER_ARCH!r}) or "
            f"LLPR-wrapped ({OUTER_ARCH!r}); got architecture_name={arch!r}."
        )

    inner = _core(wrapped)
    inner_arch = inner.get("architecture_name")
    inner_ver = inner.get("model_ckpt_version")
    if inner_arch != INNER_ARCH:
        raise ValueError(f"pet-jax expects inner {INNER_ARCH!r}; got {inner_arch!r}.")
    if not isinstance(inner_ver, int) or inner_ver < INNER_MIN_VERSION:
        raise ValueError(
            f"pet-jax accepts PET checkpoint versions {INNER_MIN_VERSION}.."
            f"{INNER_MAX_VERSION}; got v{inner_ver}. Run `mtt upgrade` on the "
            f"source ckpt."
        )
    if inner_ver > INNER_MAX_VERSION:
        raise ValueError(
            f"pet-jax accepts PET checkpoint versions {INNER_MIN_VERSION}.."
            f"{INNER_MAX_VERSION}; got v{inner_ver}, which is newer than this "
            f"pet-jax release knows about — update pet-jax."
        )

    if inner is wrapped:
        buffers = _legacy_buffers(inner["best_model_state_dict"])
    else:
        buffers = _container_buffers(wrapped)
    return inner, buffers


def _core(ckpt):
    """The architecture's own checkpoint: ``ckpt["core"]`` of a container,
    or ``ckpt`` itself in the layout from before containers."""
    return ckpt["core"] if "architecture_name" not in ckpt and "core" in ckpt else ckpt


def _legacy_buffers(state_dict):
    """Scaler and composition buffers of a PET checkpoint up to v16, where
    they are entries of the PET state dict.

    Returns ``{"scales": {target: [buffer, ...]}, "composition": {target:
    buffer}}``; each buffer is a serialized TensorMap, and the scale of a
    target is the product of its buffers.

    metatrain ckpt v13 split the single ``<target>_scaler_buffer`` into
    per-target × per-property factors. Upgraded checkpoints carry all three
    buffers, fresh v13+ ones only the pair — prefer the pair, fall back to
    the old single buffer."""
    scales, composition = {}, {}
    for key, value in state_dict.items():
        if match := re.fullmatch(r"additive_models\.0\.(.+)_composition_buffer", key):
            composition[match.group(1)] = value
        elif match := re.fullmatch(r"scaler\.(.+)_per_target_scaler_buffer", key):
            target = match.group(1)
            scales[target] = [
                value,
                state_dict[f"scaler.{target}_per_property_scaler_buffer"],
            ]
    for key, value in state_dict.items():
        match = re.fullmatch(r"scaler\.(.+)_scaler_buffer", key)
        if match and not match.group(1).endswith(("_per_target", "_per_property")):
            scales.setdefault(match.group(1), [value])
    return {"scales": scales, "composition": composition}


def _container_buffers(container):
    """Scaler and composition buffers of a PET container (v17+), laid out as
    by `_legacy_buffers`. They sit in the ``_extra_state`` of the scaler's and
    the composition model's own checkpoints, as ``(type name, buffer, _)``."""
    scaler = container["scaler"]["best_model_state_dict"]["model._extra_state"]
    scales = {target: [entry[1]] for target, entry in scaler["scales"].items()}
    additive = [
        model
        for model in container["additive_models"]
        if model["architecture_name"] == "composition"
    ]
    if len(additive) != 1 or len(container["additive_models"]) != 1:
        names = [model["architecture_name"] for model in container["additive_models"]]
        raise ValueError(
            f"pet-jax expects a composition model as the only additive model; "
            f"checkpoint has {names}."
        )
    weights = additive[0]["best_model_state_dict"]["model._extra_state"]["weights"]
    composition = {target: entry[1] for target, entry in weights.items()}
    return {"scales": scales, "composition": composition}


def _check_single_readout(state_dict):
    """Reject multi-readout checkpoints: ``UPET`` consumes only readout head 0
    (``num_readout_layers == 1``, which the feedforward featurizer guarantees),
    so a residual-featurizer ckpt would silently lose every head past index 0.
    """
    indices = set()
    for key in state_dict:
        match = re.match(r"node_heads\.energy\.(\d+)\.", key)
        if match:
            indices.add(int(match.group(1)))
    if indices != {0}:
        raise ValueError(
            f"pet-jax implements num_readout_layers == 1 (a single readout from "
            f"the final GNN layer); checkpoint exposes readout-head indices "
            f"{sorted(indices)}. Only the feedforward featurizer is supported."
        )


def _extract_metadata(pet_ckpt, buffers, variant=None):
    """Hypers, species mapping, scaler, composition shifts — all direct lookups."""
    model_data = pet_ckpt["model_data"]
    hypers = model_data["model_hypers"]

    for k, expected in REQUIRED_HYPERS.items():
        got = hypers.get(k)
        if got != expected:
            raise ValueError(
                f"pet-jax requires {k}={expected!r}; checkpoint has {got!r}. "
                f"pet-jax implements only the PET-MAD-shaped variant of PET."
            )
    for k, expected in REQUIRED_READOUT_HYPERS.items():
        got = hypers.get(k, expected)
        if got != expected:
            raise ValueError(f"pet-jax requires {k}={expected!r}; checkpoint has {got!r}.")
    if hypers.get("long_range", {}).get("enable", False):
        raise ValueError(
            "pet-jax does not implement long-range corrections; checkpoint has "
            "long_range.enable=True."
        )
    # metatrain ckpt v12 split the adaptive-selection algorithm into
    # "grid"/"solver"; all v11 checkpoints trained with grid, so an absent key
    # means grid (metatrain's own v11→v12 upgrade rule).
    method = hypers.get("adaptive_cutoff_method", "grid").lower()
    if method not in ("grid", "solver"):
        raise ValueError(
            f"unknown adaptive_cutoff_method {method!r} in checkpoint; "
            f"pet-jax implements 'grid' and 'solver'."
        )
    config = {k: hypers[k] for k in CONFIG_KEYS}
    config["adaptive_cutoff_method"] = method
    # Hyper fallbacks mirror metatrain's own upgrade rules for checkpoints
    # predating each hyper: attention_temperature (v10→v11), the
    # adaptive-selection taper width split off cutoff_width (v13→v14), and
    # charge/spin conditioning, off by default (v14→v15), the smooth attention
    # cutoff, off by default (v18→v19).
    config["attention_temperature"] = hypers.get("attention_temperature", 1.0)
    config["cutoff_width_adaptive"] = hypers.get(
        "cutoff_width_adaptive", hypers["cutoff_width"]
    )
    config["system_conditioning"] = bool(hypers.get("system_conditioning", False))
    config["max_charge"] = int(hypers.get("max_charge", 10))
    config["max_spin_multiplicity"] = int(hypers.get("max_spin_multiplicity", 10))
    config["smooth_attention_cutoff"] = bool(hypers.get("smooth_attention_cutoff", False))

    # The [low, high] range of adaptive-cutoff targets sampled in training
    # (v21); None for a model trained with a single one.
    trained_range = hypers.get("variable_num_neighbors_adaptive")
    if trained_range is not None:
        trained_range = [int(n) for n in trained_range]

    atomic_types = list(model_data["dataset_info"].atomic_types)
    config["max_atomic_number"] = max(int(z) for z in atomic_types)

    def named(*targets):
        return [t if variant is None else f"{t}/{variant}" for t in targets]

    energy_values = _scaler_values(buffers, *named("energy"))
    if energy_values is None:
        raise ValueError("checkpoint carries no energy scaler buffer.")
    energy_scale = float(energy_values.item())

    # Non-conservative scales (direct-capable checkpoints only): force is one
    # std per trained species, stress a scalar.
    force_scale = _scaler_values(buffers, *named(*FORCE_TARGETS))
    stress_values = _scaler_values(buffers, *named("non_conservative_stress"))
    stress_scale = float(stress_values.item()) if stress_values is not None else None

    comp = parse_metatensor_buffer(buffers["composition"][named("energy")[0]])
    comp_samples = comp["blocks/0/samples.npy"]
    comp_values = comp["blocks/0/values.npy"].flatten()
    shifts = {int(s[0]): float(v) for s, v in zip(comp_samples, comp_values)}

    return {
        "config": config,
        "num_neighbors_adaptive_range": trained_range,
        "atomic_types": atomic_types,
        "energy_scale": energy_scale,
        "force_scale": force_scale,
        "stress_scale": stress_scale,
        "shifts": shifts,
    }


def _scaler_values(buffers, *targets):
    """Scale values as a flat array for the first of ``targets`` present in the
    checkpoint, or None if none of them is.

    Several names per target exist only because metatrain renamed the
    direct-force target between PET-MAD v1.5 and v1.6; see ``_HEAD_SCOPES``."""
    for target in targets:
        if target in buffers["scales"]:
            values = 1.0
            for buf in buffers["scales"][target]:
                values = values * parse_metatensor_buffer(buf)["blocks/0/values.npy"]
            return values.flatten()
    return None


def parse_metatensor_buffer(buf_tensor):
    """A metatensor TensorMap serialized to a uint8 torch buffer is a zip of .npy."""
    data = buf_tensor.numpy().tobytes()
    out = {}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            out[name] = np.load(io.BytesIO(zf.read(name)))
    return out


# -- state_dict -> Flax param tree --


_SKIP_PREFIXES = (
    "_mts_helper",
    "species_to_species_index",
    "scaler.",
    "additive_models.",
    "long_range_featurizer.",
)

# Readout-head params nest under energy_head/, the rest under backbone/
# (UPET = Backbone + Energy).
_HEAD_PREFIXES = ("node_heads_", "node_last_", "edge_heads_", "edge_last_")


_READOUT_PREFIXES = ("node_heads.", "edge_heads.", "node_last_layers.", "edge_last_layers.")


def _select_variant(state_dict, variant):
    """Keep the readout heads of one target variant, under the plain target
    names: with ``variant="pbe"``, ``node_heads.energy/pbe.…`` becomes
    ``node_heads.energy.…`` and ``node_heads.energy.…`` is dropped."""
    out = {}
    found = set()
    for key, value in state_dict.items():
        if not key.startswith(_READOUT_PREFIXES):
            out[key] = value
            continue
        target = key.split(".")[1]
        base, _, key_variant = target.partition("/")
        found.add(key_variant or None)
        if (key_variant or None) == variant:
            out[key.replace(target, base)] = value
    if variant not in found:
        raise ValueError(
            f"checkpoint has no target variant {variant!r}; it has "
            f"{sorted(found, key=str)}."
        )
    return out


def _convert_state_dict(state_dict):
    """Raw PyTorch state dict -> flat Flax param dict (keys scoped by module)."""
    import torch

    out = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key.startswith(_SKIP_PREFIXES):
            continue

        new_key = _rename_key(key)
        np_value = value.cpu().numpy()
        new_key, np_value = _finalize_key(new_key, np_value)
        scoped = _scope_key(new_key, key)
        # The rename pipeline must be injective: a collision means two source
        # tensors landed on one Flax parameter, silently discarding one.
        if scoped in out:
            raise ValueError(
                f"state-dict key {key!r} maps onto {scoped!r}, already written "
                f"by another key — the rename rules are ambiguous for this "
                f"checkpoint."
            )
        out[scoped] = jnp.array(np_value)
    return out


# Readout target name, as spelled in the state-dict key -> Flax head-module
# scope. The direct-force target is ``non_conservative_forces`` up to PET-MAD
# v1.5 and ``non_conservative_force`` from v1.6 on; metatrain renamed it
# without bumping the checkpoint version, so the head name — never the
# checkpoint version — is what decides the scope, and both spellings map to
# the same head.
_HEAD_SCOPES = {
    "energy": "energy_head",
    "non_conservative_forces": "forces_head",
    "non_conservative_force": "forces_head",
    "non_conservative_stress": "stress_head",
}

# Both spellings, for the scaler buffers, which are named after the target too.
FORCE_TARGETS = ("non_conservative_forces", "non_conservative_force")


def _scope_key(key, orig_key):
    """Nest a flat key under its module scope: a per-target head module for
    readout heads (``energy_head`` / ``forces_head`` / ``stress_head``),
    ``backbone`` for everything else.

    Head keys are ``<head>.<target>.…``, so the target is the second segment —
    matched exactly, since a substring test cannot tell the two spellings of
    the direct-force target apart."""
    if not key.startswith(_HEAD_PREFIXES):
        return f"backbone.{key}"
    target = orig_key.split(".")[1]
    if target not in _HEAD_SCOPES:
        # Never guess: a misrouted head silently overwrites another head's weights.
        raise ValueError(
            f"unknown readout target {target!r} in state-dict key {orig_key!r}; "
            f"pet-jax maps {sorted(_HEAD_SCOPES)}."
        )
    return f"{_HEAD_SCOPES[target]}.{key}"


def _rename_key(key):
    """PyTorch state-dict key -> Flax parameter-tree key."""
    new_key = key

    new_key = new_key.replace("center_contraction", "center_contract")
    new_key = new_key.replace("center_expansion", "center_expand")
    new_key = new_key.replace("norm_attention", "norm_attn")
    new_key = new_key.replace("input_linear", "qkv")
    new_key = new_key.replace("output_linear", "out")
    new_key = new_key.replace("combination_norms", "comb_norms")
    new_key = new_key.replace("combination_mlps", "comb_mlps")

    if "gnn_layers" in new_key:
        new_key = new_key.replace("edge_embedder", "edge_embed")
        new_key = new_key.replace("neighbor_embedder", "neighbor_embed")

    if ".norm_center_features." in new_key:
        new_key = new_key.replace(".norm_center_features.", ".norm_center.")

    new_key = new_key.replace(".mlp.w_in.", ".mlp_in.")
    new_key = new_key.replace(".mlp.w_out.", ".mlp_out.")
    new_key = new_key.replace(".center_mlp.w_in.", ".center_mlp_in.")
    new_key = new_key.replace(".center_mlp.w_out.", ".center_mlp_out.")

    if new_key.endswith((".weight", ".bias")):
        parts = new_key.split(".")
        # Readout heads, any target name (energy / non_conservative_forces / ...):
        #   <head>.<target>.<readout>.<dense>.<w|b> -> <head>_<readout>.<dense>.<w|b>
        if parts[0] in ("node_heads", "edge_heads"):
            new_key = f"{parts[0]}_{parts[2]}." + ".".join(parts[3:])
        #   <head>_layers.<target>.<readout>.<target>___0.<w|b> -> <short>_<readout>.<w|b>
        elif parts[0] in ("node_last_layers", "edge_last_layers"):
            short = parts[0].replace("_layers", "")
            new_key = f"{short}_{parts[2]}." + ".".join(parts[4:])

    return new_key


def _finalize_key(new_key, np_value):
    """Apply Flax suffix rules (.weight -> .kernel/.embedding/.scale) and
    flatten layer indices to Flax's ``Module_<i>`` naming. Returns the final
    key and (possibly transposed) value."""
    if new_key.endswith(".weight"):
        is_true_embed = "embed" in new_key.lower() and ".edge_embed." not in new_key
        if is_true_embed:
            new_key = new_key.replace(".weight", ".embedding")
        elif "norms" in new_key or ".norm_" in new_key:
            new_key = new_key.replace(".weight", ".scale")
        else:
            if np_value.ndim == 2:
                np_value = np_value.T
            new_key = new_key.replace(".weight", ".kernel")

    new_key = re.sub(
        r"gnn_layers\.(\d+)\.trans\.layers\.(\d+)\.",
        r"gnn_layers_\1_trans_layers_\2.",
        new_key,
    )
    new_key = new_key.replace(".attention.", ".Attention_0.")
    new_key = re.sub(r"gnn_layers\.(\d+)\.", r"gnn_layers_\1_", new_key)
    new_key = re.sub(r"node_embedders\.(\d+)", r"node_embedders_\1", new_key)
    new_key = re.sub(r"comb_norms\.(\d+)", r"comb_norms_\1", new_key)
    new_key = re.sub(r"comb_mlps\.(\d+)\.", r"comb_mlps_\1.", new_key)

    for regex, sub in (
        (r"_compress\.0\.", r"_compress.Dense_0."),
        (r"_compress\.2\.", r"_compress.Dense_1."),
        (r"comb_mlps_(\d+)\.0\.", r"comb_mlps_\1.Dense_0."),
        (r"comb_mlps_(\d+)\.2\.", r"comb_mlps_\1.Dense_1."),
        (r"node_heads_(\d+)\.0\.", r"node_heads_\1.Dense_0."),
        (r"node_heads_(\d+)\.2\.", r"node_heads_\1.Dense_1."),
        (r"edge_heads_(\d+)\.0\.", r"edge_heads_\1.Dense_0."),
        (r"edge_heads_(\d+)\.2\.", r"edge_heads_\1.Dense_1."),
        (r"system_conditioning\.project\.0\.", r"system_conditioning.project.Dense_0."),
        (r"system_conditioning\.project\.2\.", r"system_conditioning.project.Dense_1."),
    ):
        new_key = re.sub(regex, sub, new_key)

    return new_key, np_value


def _scatter_species_embeddings(flat, atomic_types, n_rows):
    """Re-index species-embedding rows to atomic number: trained row ``i`` ->
    row ``Z = atomic_types[i]``. Untrained rows stay zero. The conditioning
    tables are indexed by charge / multiplicity, not species, and stay put."""
    rows = np.asarray([int(z) for z in atomic_types])
    for key in list(flat):
        if key.endswith(".embedding") and "system_conditioning" not in key:
            table = np.asarray(flat[key])
            scattered = np.zeros((n_rows, table.shape[1]), dtype=table.dtype)
            scattered[rows] = table
            flat[key] = jnp.array(scattered)


_CHARGE_TABLE = "backbone.system_conditioning.charge_embedding.embedding"
_SPIN_TABLE = "backbone.system_conditioning.spin_multiplicity_embedding.embedding"


def _layout_conditioning_tables(flat, max_charge):
    """Re-index the conditioning tables by value, the way species tables are
    indexed by Z: upstream stores charge ``c`` at row ``c + max_charge`` and
    multiplicity ``m`` at row ``m - 1``. Rolling the charge table puts ``c``
    at row ``c`` for ``c >= 0`` and at row ``size + c`` for ``c < 0``, which
    is where a negative index lands; the spin table gets an unused row 0."""
    charge = np.asarray(flat[_CHARGE_TABLE])
    flat[_CHARGE_TABLE] = jnp.array(np.roll(charge, -max_charge, axis=0))
    spin = np.asarray(flat[_SPIN_TABLE])
    flat[_SPIN_TABLE] = jnp.array(
        np.concatenate([np.zeros((1, spin.shape[1]), dtype=spin.dtype), spin])
    )


def _unflatten(flat):
    """Dotted-key flat dict -> nested dict under ``{"params": ...}``."""
    nested = {}
    for key, value in flat.items():
        parts = key.split(".")
        d = nested
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return {"params": nested}
