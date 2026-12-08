"""Run UPET as a kUPS (https://github.com/cusp-ai-oss/kups) potential.

``upet_energy`` is the energy function; ``make_upet_potential`` and
``make_upet_from_state`` wrap it like kUPS's ``tojax`` factories. Needs
``pip install "pet-jax[kups]"`` and Python >= 3.12.

kUPS builds the raw neighbour list. ``k_sel`` lives on the state
(``UPETParameters``) and grows through kUPS's assertion-and-fix loop, which
replaces the calculator's host-side sizing.
"""

import numpy as np
import jax
import jax.numpy as jnp

import warnings

from kups.core import units
from kups.core.capacity import Capacity, LensCapacity
from kups.core.cell import AnyPeriodicity
from kups.core.data import Table
from kups.core.geometry import Geometry, PositionsAndCell
from kups.core.lens import Lens, View
from kups.core.neighborlist import (
    AdaptiveNeighborList,
    IsNeighborListState,
    IsUniversalNeighborlistParams,
    NeighborList,
    NeighborListFactory,
    NeighborListPoints,
)
from kups.core.patch import IdPatch, Patch, WithPatch
from kups.core.potential import EMPTY_LENS, Potential, PotentialOut
from kups.core.typing import HasAtomicNumbers, HasCell, IsState, ParticleId, SystemId
from kups.core.units import catalog as u
from kups.core.utils.jax import dataclass, field
from kups.core.utils.kahan import KahanSummand
from kups.potential.common.energy import FullSumComposer, PotentialFromEnergy
from kups.potential.common.graph import (
    GRAPH_GEOMETRY,
    GraphConstructor,
    GraphInputConstructor,
    GraphPotentialInput,
)

from typing import Any, Literal, NamedTuple, Protocol

from .convert import load_checkpoint
from .model import UPET
from .select import truncate_edges
from .structure import center_order, corresponding_edges
from .utils import cast_floats

# -- the model bundle and the sizing state --


class IsUPETParticles(NeighborListPoints, HasAtomicNumbers, Protocol):
    """Particle protocol: positions, atomic numbers, system, inclusion, exclusion."""


class Conditioning(Protocol):
    """Returns per-system charge and spin multiplicity, integer arrays of
    shape ``(n_systems,)``. Not validated: out-of-range values give NaN."""

    def __call__(self, systems: Table[SystemId, Any]) -> tuple[jax.Array, jax.Array]: ...


@dataclass
class UPETParameters:
    """Capacity of the selected neighbour list, held on the state.

    Attributes:
        k_sel: Neighbours per atom. Grows on overflow; twice the checkpoint's
            ``num_neighbors_adaptive`` is a good start.
        growth_base: On overflow, ``k_sel`` is rounded up from the largest
            selected count to the next integer power of this base (1.25: at
            most 25 % above the count).
    """

    k_sel: int = field(static=True)
    growth_base: float = field(static=True, default=1.25)


@dataclass
class UPETMliap:
    """A converted checkpoint for kUPS.

    Attributes:
        model: The ``UPET`` module.
        params: Flax parameters, in the working dtype.
        cutoff: Per-system radius of the raw neighbour list.
        shifts: Composition shift per atomic number, NaN for untrained
            species; ``None`` for raw model energies.
        num_neighbors_adaptive: Per-atom selection target.
        conditioning: Reads charge and spin multiplicity off the systems
            table; required for a conditioned checkpoint.
        no_shadow: Cut gradients through the adaptive cutoffs.
    """

    model: UPET = field(static=True)
    params: Any
    cutoff: Table[SystemId, units.Length]
    shifts: jax.Array | None
    num_neighbors_adaptive: int = field(static=True)
    conditioning: Conditioning | None = field(static=True, default=None)
    no_shadow: bool = field(static=True, default=False)

    @classmethod
    def from_checkpoint(
        cls,
        folder,
        *,
        dtype=jnp.float32,
        add_offset=True,
        cutoff_override=None,
        num_neighbors_adaptive=None,
        conditioning=None,
        no_shadow=False,
        matmul_precision="highest",
    ) -> "UPETMliap":
        """Load a pet-jax checkpoint directory. The model runs in ``dtype``;
        shifts are added in the default float dtype: fp64 under x64, fp32
        with a warning otherwise.

        ``matmul_precision`` sets ``jax_default_matmul_precision`` globally;
        anything below ``"highest"`` allows TF32 on NVIDIA GPUs. ``None``
        leaves the config alone."""
        if matmul_precision is not None:
            jax.config.update("jax_default_matmul_precision", matmul_precision)
        params, metadata = load_checkpoint(folder)
        config = metadata["config"]
        model = UPET(**config)
        if model.system_conditioning and conditioning is None:
            raise ValueError(
                "this checkpoint is charge/spin conditioned; pass `conditioning` "
                "to read the per-system values off the systems table."
            )
        shifts = None
        if add_offset:
            if not jax.config.jax_enable_x64:
                warnings.warn(
                    "without jax_enable_x64 the composition shifts are added and "
                    "summed in float32, which costs digits in the total energies "
                    "(forces are unaffected). Enable x64, or pass add_offset=False "
                    "for raw model energies.",
                    stacklevel=2,
                )
            shifts = np.full(model.max_atomic_number + 1, np.nan, dtype=np.float64)
            for z, value in metadata["shifts"].items():
                shifts[int(z)] = value
            shifts = jnp.asarray(shifts)
        cutoff = config["cutoff"] if cutoff_override is None else cutoff_override
        return cls(
            model=model,
            params=cast_floats(params, dtype),
            cutoff=Table((SystemId(0),), jnp.array([float(cutoff)]) * u.angstrom),
            shifts=shifts,
            num_neighbors_adaptive=(
                config["num_neighbors_adaptive"]
                if num_neighbors_adaptive is None
                else num_neighbors_adaptive
            ),
            conditioning=conditioning,
            no_shadow=no_shadow,
        )

    @property
    def dtype(self):
        return jax.tree.leaves(self.params)[0].dtype


class UPETInput(NamedTuple):
    """``parameters`` of the energy function."""

    mliap: UPETMliap
    k_sel: Capacity[int]


UPETGraphInput = GraphPotentialInput[
    UPETInput, IsUPETParticles, HasCell[AnyPeriodicity], Literal[2]
]


# -- the energy function --


def upet_energy(
    inp: UPETGraphInput,
) -> WithPatch[Table[SystemId, units.Energy], IdPatch[Any]]:
    """Per-system UPET energies on a kUPS graph."""
    mliap, k_sel = inp.parameters
    model, dtype = mliap.model, mliap.dtype
    particles, systems, edges = inp.graph.particles, inp.graph.systems, inp.graph.edges
    p = particles.data
    n = particles.size

    # kUPS points padded edges at row n, pet-jax's dummy atom.
    valid = p.system.valid_mask
    atom_mask = jnp.pad(valid, (0, 1), constant_values=False)
    atomic_numbers = jnp.pad(p.atomic_numbers, (0, 1), constant_values=0)

    indices = edges.indices.indices_in(particles.keys)
    pair_mask = (indices < n).all(axis=-1)
    R_ij = edges.difference_vectors(particles, systems).to(u.angstrom)[:, 0]
    order = center_order(indices[:, 0], pair_mask)
    centers, others = indices[order, 0], indices[order, 1]
    cell_shifts, pair_mask, R_ij = edges.shifts[order, 0], pair_mask[order], R_ij[order]
    reverse = corresponding_edges(centers, others, cell_shifts, pair_mask)
    # kUPS silently truncates an overflowing edge list, which inflates the
    # counts below. Only a complete (symmetric) list may grow k_sel.
    complete = jnp.all(
        ~pair_mask
        | (
            pair_mask[reverse]
            & (centers[reverse] == others)
            & (others[reverse] == centers)
            & (cell_shifts[reverse] == -cell_shifts).all(axis=-1)
        )
    )

    truncated, truncation = truncate_edges(
        R_ij.astype(dtype),
        centers,
        others,
        reverse,
        pair_mask,
        atomic_numbers,
        atom_mask,
        k_sel.size,
        mliap.num_neighbors_adaptive,
        model.cutoff,
        model.cutoff_width_adaptive,
        method=model.adaptive_cutoff_method,
        no_shadow=mliap.no_shadow,
    )
    k_sel.generate_assertion(jnp.where(complete, truncation.counts.max(), 0))

    conditioning = {}
    if mliap.conditioning is not None:
        charge, spin_multiplicity = mliap.conditioning(systems)
        per_atom = p.system.raw_indices
        conditioning = {
            "charge": jnp.pad(charge[per_atom], (0, 1)),
            "spin_multiplicity": jnp.pad(spin_multiplicity[per_atom], (0, 1)),
        }

    energies = model.apply(mliap.params, **truncated, **conditioning)
    energies = energies[:n].astype(p.positions.dtype)
    if mliap.shifts is not None:
        energies = energies + jnp.where(valid, mliap.shifts[p.atomic_numbers], 0.0)
    return WithPatch(p.system.sum_over(energies * u.eV), IdPatch[Any]())


# -- factories, mirroring kups.potential.mliap.tojax --


def make_upet_potential(
    particles_view: View[Any, Table[ParticleId, IsUPETParticles]],
    systems_view: View[Any, Table[SystemId, HasCell[AnyPeriodicity]]],
    neighborlist_view: View[Any, NeighborList[Literal[2]]],
    model_view: View[Any, UPETMliap],
    k_sel_view: View[Any, Capacity[int]],
    gradient_lens: Lens[UPETGraphInput, Any],
    hessian_lens: Lens[Any, Any],
    hessian_idx_view: View[Any, Any],
    patch_idx_view: View[Any, PotentialOut[Any, Any]] | None = None,
    out_cache_lens: Lens[Any, KahanSummand[PotentialOut[Any, Any]]] | None = None,
) -> PotentialFromEnergy[Any, UPETGraphInput, Any, Any, Patch[Any]]:
    """UPET potential from views into an arbitrary state."""
    graph = GraphConstructor(
        particles=particles_view,
        systems=systems_view,
        neighborlist=neighborlist_view,
        probe=None,
    )
    composer = FullSumComposer(
        GraphInputConstructor(graph, lambda s: UPETInput(model_view(s), k_sel_view(s)))
    )
    return PotentialFromEnergy(
        composer=composer,
        energy_fn=upet_energy,
        gradient_lens=gradient_lens,
        hessian_lens=hessian_lens,
        hessian_idx_view=hessian_idx_view,
        cache_lens=out_cache_lens,
        patch_idx_view=patch_idx_view,
    )


class IsUPETState(
    IsState[IsUPETParticles, HasCell[AnyPeriodicity]],
    IsNeighborListState[IsUniversalNeighborlistParams],
    Protocol,
):
    """Particles, systems, neighbour-list parameters and ``upet_params``."""

    @property
    def upet_params(self) -> UPETParameters: ...


def make_upet_from_state(
    state: Lens[Any, IsUPETState],
    *,
    parameters: UPETMliap,
    gradient: Lens[Geometry, PositionsAndCell[units.Length]] | None = None,
    neighborlist_factory: NeighborListFactory[Any] = AdaptiveNeighborList.from_state,
) -> Potential[Any, Any, Any, Patch[Any]]:
    """UPET potential for a state with ``particles``, ``systems``,
    ``neighborlist_params`` and ``upet_params``. ``gradient`` is a kUPS filter
    such as ``POSITIONS_AND_CELL``; ``None`` gives energies only."""
    gradient_lens = EMPTY_LENS if gradient is None else GRAPH_GEOMETRY.nest(gradient)
    k_sel_lens = state.focus(lambda x: x.upet_params).focus(lambda x: x.k_sel)

    def k_sel_view(s) -> Capacity[int]:
        sizing = state(s).upet_params
        return LensCapacity(sizing.k_sel, k_sel_lens, base=sizing.growth_base)

    def neighborlist_view(s) -> NeighborList[Literal[2]]:
        return neighborlist_factory(state(s), parameters.cutoff)

    return make_upet_potential(
        state.focus(lambda x: x.particles),
        state.focus(lambda x: x.systems),
        neighborlist_view,
        lambda s: parameters,
        k_sel_view,
        gradient_lens,
        EMPTY_LENS,
        EMPTY_LENS,
    )


__all__ = [
    "UPETMliap",
    "UPETParameters",
    "UPETInput",
    "IsUPETParticles",
    "IsUPETState",
    "upet_energy",
    "make_upet_potential",
    "make_upet_from_state",
]
