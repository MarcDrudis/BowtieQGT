# SPDX-License-Identifier: Apache-2.0
# (C) Copyright IBM 2025.

"""Overlaps that involve MPS factors, contracted as batched tensor networks. Experimental.

The overlap ``⟨x|y⟩`` of two tangents is one tensor network: the conjugated factors of ``x``
and the factors of ``y``, joined on their shared qubits, with every other qubit projected onto
``|0⟩``. Statevector factors are single tensors, MPS factors chains of sites; split terms
simply contribute several factors.

Many pairs give the same network up to the tensor values. They form a :class:`Group`: the
network is stored once, and each pair is a row of integers naming the bowtie and the site that
fill each slot. A group is evaluated by gathering every slot with one array index, stacking
the pairs on a batch index and contracting them in one call, with the contraction path found
once per group and bond sizes and then reused.

Slot kinds and their tensors (``D`` is the padded bond of the MPS, see
:func:`bowtie_qgt.mps.padded_bond`):

* ``("sv", kept)``: statevector factor projected onto the shared qubits; ``kept[a]`` tells
  whether tensor axis ``a`` stays open (shape ``(2,) * sum(kept)``).
* ``("site",)``: MPS site on a shared qubit, ``(D, 2, D)``.
* ``("capped",)``: MPS site inside the shared range but on an unshared qubit, projected onto
  ``|0⟩``, ``(D, D)``.
* ``("left",)``, ``("right",)``: the projected ends of an MPS outside its shared range,
  ``(D,)`` (see :func:`bowtie_qgt.mps.boundaries`).
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import count

import numpy as np

from bowtie_qgt.mps import boundaries, pad, padded_bond

MPS_SLOTS = ("site", "capped", "left", "right")


@dataclass
class Group:
    """Pairs whose overlaps are the same tensor network up to the tensor values."""

    inputs: tuple  # index labels of every slot
    slots: tuple  # kind of every slot, see the module docstring
    bra: tuple  # whether each slot is on the conjugated side
    scalar_bra: tuple  # whether each scalar column is on the conjugated side
    pairs: np.ndarray  # (P,) positions in non_zero_indices
    bowtie: np.ndarray  # (P, slots) bowtie that fills each slot
    index: np.ndarray  # (P, slots) chain site or cut of that bowtie (0 for statevectors)
    scalars: np.ndarray  # (P, scalar columns) factors without shared qubits: only ⟨0|f⟩ enters


def _network(x_factors, y_factors, is_mps, orders):
    """Key and integer row of the network of ``⟨x|y⟩``, see :func:`plan`."""
    x_qubits = set().union(*(active for _, active in x_factors))
    y_qubits = set().union(*(active for _, active in y_factors))
    shared = {q: n for n, q in enumerate(sorted(x_qubits & y_qubits))}  # labels by position
    bonds = count(len(shared))
    inputs, slots, bra, bowtie, index, scalar_bra, scalars = [], [], [], [], [], [], []

    def add(labels, slot, conj, b, k):
        inputs.append(labels)
        slots.append(slot)
        bra.append(conj)
        bowtie.append(b)
        index.append(k)

    for conj, factors, other in ((True, x_factors, y_qubits), (False, y_factors, x_qubits)):
        for b, active in factors:
            if not other.intersection(active):
                scalar_bra.append(conj)
                scalars.append(b)
            elif not is_mps[b]:
                axes = list(reversed(active))  # statevector axis a is qubit axes[a]
                kept = tuple(q in other for q in axes)
                add(tuple(shared[q] for q in axes if q in other), ("sv", kept), conj, b, 0)
            else:
                chain = [active[q] for q in orders[b]]  # qubit at each chain site
                on = [k for k, q in enumerate(chain) if q in other]
                bond = next(bonds)
                add((bond,), ("left",), conj, b, on[0])
                for k in range(on[0], on[-1] + 1):
                    following = next(bonds)
                    if chain[k] in other:
                        add((bond, shared[chain[k]], following), ("site",), conj, b, k)
                    else:
                        add((bond, following), ("capped",), conj, b, k)
                    bond = following
                add((bond,), ("right",), conj, b, on[-1] + 1)
    key = (tuple(inputs), tuple(slots), tuple(bra), tuple(scalar_bra))
    return key, bowtie, index, scalars


def plan(pairs, factors, is_mps, orders) -> list[Group]:
    """Group the overlaps of ``pairs`` by network.

    Args:
        pairs: ``(position, i, j)`` for every pair to plan, ``position`` being its index in
            ``non_zero_indices``.
        factors: :attr:`BowtieQGT.factors`.
        is_mps: :attr:`BowtieQGT.is_mps`.
        orders: Chain order of every MPS bowtie (:func:`bowtie_qgt.mps.chain_order`).
    """
    rows = defaultdict(lambda: ([], [], [], []))  # key -> positions, bowties, indices, scalars
    for position, i, j in pairs:
        key, bowtie, index, scalars = _network(factors[i], factors[j], is_mps, orders)
        for column, value in zip(rows[key], (position, bowtie, index, scalars)):
            column.append(value)
    groups = []
    for (inputs, slots, bra, scalar_bra), (positions, bowtie, index, scalars) in rows.items():
        p = len(positions)
        groups.append(
            Group(
                inputs, slots, bra, scalar_bra,
                pairs=np.array(positions),
                bowtie=np.array(bowtie, dtype=np.int64).reshape(p, len(slots)),
                index=np.array(index, dtype=np.int64).reshape(p, len(slots)),
                scalars=np.array(scalars, dtype=np.int64).reshape(p, len(scalar_bra)),
            )
        )  # fmt: skip
    return groups


def statevector_bowties(groups: list[Group]) -> set[int]:
    """Bowties that some group uses as a statevector slot."""
    used = set()
    for g in groups:
        for t, slot in enumerate(g.slots):
            if slot[0] == "sv":
                used.update(g.bowtie[:, t].tolist())
    return used


class Operands:
    """The states of one :meth:`BowtieQGT.evaluate` call, laid out for gathering.

    MPS bowties with the same padded bond share one stack of sites and one stack of boundaries,
    statevectors of the same width one stack of tensors; :func:`contract` picks rows of these
    stacks. The MPS stacks live on the device; the statevectors, which can be far larger, stay
    in host memory and only the rows of one batch are copied over.
    """

    def __init__(self, statevectors: dict, mps: dict, n_bowties: int, xp=np):
        self.xp = xp
        self.bond = np.zeros(n_bowties, dtype=np.int64)  # padded bond of every MPS bowtie
        self.site_row = np.zeros(n_bowties, dtype=np.int64)  # its first row in the site stack
        self.cut_row = np.zeros(n_bowties, dtype=np.int64)  # its first row in the boundary stacks
        self.stacks = {kind: {} for kind in MPS_SLOTS}  # kind -> bond -> stacked array
        by_bond = defaultdict(list)
        for b, sites in mps.items():
            self.bond[b] = padded_bond(sites)
            by_bond[self.bond[b]].append(b)
        for bond, members in by_bond.items():
            padded = [pad(mps[b], bond) for b in members]
            ends = [boundaries(p) for p in padded]
            sizes = np.array([len(p) for p in padded])
            self.site_row[members] = np.cumsum(sizes) - sizes
            self.cut_row[members] = np.cumsum(sizes + 1) - (sizes + 1)
            sites = xp.asarray(np.concatenate(padded))
            self.stacks["site"][bond] = sites
            self.stacks["capped"][bond] = sites[:, :, 0, :]
            self.stacks["left"][bond] = xp.asarray(np.concatenate([left for left, _ in ends]))
            self.stacks["right"][bond] = xp.asarray(np.concatenate([right for _, right in ends]))
        self.sv_row = np.zeros(n_bowties, dtype=np.int64)
        self.statevectors = {}  # width -> (count, 2, ..., 2), NumPy
        by_width = defaultdict(list)
        for b, tensor in statevectors.items():
            by_width[tensor.ndim].append(b)
        for width, members in by_width.items():
            self.sv_row[members] = np.arange(len(members))
            self.statevectors[width] = np.stack([statevectors[b] for b in members])

    def rows(self, slot, bowtie, index):
        """Rows of :meth:`source` that hold the tensors of ``(bowtie, index)``, as NumPy."""
        if slot[0] == "sv":
            return self.sv_row[bowtie]
        first = self.site_row if slot[0] in ("site", "capped") else self.cut_row
        return first[bowtie] + index

    def source(self, slot, bond):
        """The stack a slot gathers from: one row per bowtie (statevectors, projected onto the
        kept axes) or per site or cut (MPS)."""
        if slot[0] == "sv":
            projection = tuple(slice(None) if kept else 0 for kept in slot[1])
            return self.statevectors[len(slot[1])][(slice(None), *projection)]
        return self.stacks[slot[0]][bond]


@cache
def _path_optimizer():
    """cotengra's everyday optimizer, kept in this process: by default it searches bigger
    networks in a forked process pool, which is unsafe next to CUDA and takes extra cores."""
    import cotengra as ctg

    return ctg.AutoOptimizer(parallel=False)


def _shape(slot, bond):
    kind = slot[0]
    if kind == "sv":
        return (2,) * sum(slot[1])
    return {"site": (bond, 2, bond), "capped": (bond, bond)}.get(kind, (bond,))


def contract(groups, operands, zeros, cache, max_bytes=256 << 20):
    """Overlaps ``⟨x|y⟩`` of every planned pair.

    Args:
        groups: From :func:`plan`.
        operands: The states, as :class:`Operands`.
        zeros: ``⟨0|b⟩`` of every bowtie, for the factors without shared qubits.
        cache: Contraction paths by ``(group, bonds)`` and compiled contractions by
            ``(group, bonds, batch size)``; filled on first use and reused by later calls.
        max_bytes: Size of the stacked operands of one batch.

    Returns:
        ``(positions, values)``: positions in ``non_zero_indices`` and the overlaps.
    """
    import cotengra as ctg

    xp = operands.xp
    positions, outputs, scalars = [], [], []
    for g_id, g in enumerate(groups):
        mps_columns = [t for t, slot in enumerate(g.slots) if slot[0] in MPS_SLOTS]
        bonds = operands.bond[g.bowtie[:, mps_columns]]
        # Pairs of one group can still differ in their bond sizes: one batch per combination.
        if mps_columns:
            combinations, which = np.unique(bonds, axis=0, return_inverse=True)
        else:  # only statevector slots (the MPS factors share no qubit)
            combinations, which = np.zeros((1, 0), dtype=np.int64), np.zeros(len(g.pairs), int)
        for u, combination in enumerate(combinations):
            rows = np.flatnonzero(which.ravel() == u)
            bond = dict(zip(mps_columns, combination.tolist()))
            shapes = [_shape(slot, bond.get(t)) for t, slot in enumerate(g.slots)]
            size = {i: d for labels, shape in zip(g.inputs, shapes) for i, d in zip(labels, shape)}
            key = (g_id, tuple(combination.tolist()))
            if key not in cache:
                # ponytail: cotengra's everyday optimizer; a longer hyper-optimization can find
                # cheaper paths for big networks, at ~0.1-1 s per network.
                tree = ctg.array_contract_tree(g.inputs, (), size, optimize=_path_optimizer())
                cache[key] = tree.get_path()
            batch = max(size) + 1  # a label no slot uses
            batched_inputs = [(batch, *labels) for labels in g.inputs]
            sources = [operands.source(slot, bond.get(t)) for t, slot in enumerate(g.slots)]
            # The rows of every slot and pair, copied to the device at once for the MPS stacks.
            host_table = np.stack(
                [
                    operands.rows(slot, g.bowtie[rows, t], g.index[rows, t])
                    for t, slot in enumerate(g.slots)
                ],
                axis=1,
            )
            table = xp.asarray(host_table)
            pair_bytes = 16 * sum(int(np.prod(shape)) for shape in shapes)
            step = max(1, max_bytes // pair_bytes)
            for start in range(0, len(rows), step):
                chunk = rows[start : start + step]
                arrays = []
                for t, source in enumerate(sources):
                    on_host = isinstance(source, np.ndarray)  # statevectors, see Operands
                    a = xp.asarray(
                        source[(host_table if on_host else table)[start : start + step, t]]
                    )
                    arrays.append(a.conj() if g.bra[t] else a)
                compiled = (*key, len(chunk))
                if compiled not in cache:  # parsing the contraction costs as much as running it
                    # ponytail: one entry per batch size seen; the last chunk of a group adds
                    # sizes when bonds change between calls.
                    cache[compiled] = ctg.array_contract_expression(
                        batched_inputs,
                        (batch,),
                        {**size, batch: len(chunk)},
                        optimize=cache[key],
                    )
                # cotengra's own batched matmuls: the backend einsum (cupy's) is far slower for
                # these many small contractions.
                outputs.append(cache[compiled](*arrays, implementation="cotengra"))
                scalar = zeros[g.scalars[chunk]]
                scalar = np.where(np.array(g.scalar_bra, dtype=bool), scalar.conj(), scalar)
                positions.append(g.pairs[chunk])
                scalars.append(scalar.prod(axis=1))
    if not positions:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=complex)
    values = xp.concatenate(outputs)  # one transfer back from the device
    values = values.get() if xp is not np else values
    return np.concatenate(positions), values * np.concatenate(scalars)
