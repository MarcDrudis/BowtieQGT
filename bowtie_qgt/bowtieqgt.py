# SPDX-License-Identifier: Apache-2.0
# (C) Copyright IBM 2025.

"""Bowtie Quantum Geometric Tensor (QGT) computation module.

This module computes the Quantum Geometric Tensor (QGT), McLachlan gradients and the
energy variance of a parameterized quantum circuit with the "bowtie" method. Each
parameter and each Hamiltonian term gets an auxiliary circuit (a bowtie) restricted
to its light cone, so the cost is exponential in the light-cone width rather than in
the total number of qubits.

All quantities come out of a single complex matrix, the *generalized QGT*: the
connected QGT of the circuit extended by one first-order Trotter step of the
Hamiltonian. See :class:`BowtieQGT` for the conventions.

Example:
    >>> bowtie = BowtieQGT(qc, hamiltonian)
    >>> generalized_qgt, energy = bowtie.evaluate(parameter_values)
    >>> qgt = bowtie.extract_qgt(generalized_qgt)
    >>> b = bowtie.extract_gradient(generalized_qgt, which="real_time")
    >>> theta_dot = np.linalg.solve(qgt + 1e-6 * np.eye(len(b)), b)
"""

import multiprocessing
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import combinations, count, product, repeat
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from tqdm import tqdm

from bowtie_qgt.bowtie_circuits import (
    observable_bowtie,
    parameter_bowtie,
    remove_idle_qubits,
    validate_circuit,
)


def zeroth(tensor: np.ndarray):
    """Returns tensor[0,0,0,0,...] of a given ndarray"""
    return tensor[(0,) * tensor.ndim]


def get_slice(AB: tuple[int], BC: tuple[int]):
    """Generate slice indices for projecting ψ_AB onto the overlap region with ψ_BC.

    Computes the slice to apply to statevector ψ_AB when computing its overlap
    with ψ_BC. The Hilbert space is decomposed into three regions:

    - Region A: qubits where only ψ_AB has support (projected to ``|0⟩``)
    - Region B: qubits where both ψ_AB and ψ_BC have support (overlap computed)
    - Region C: qubits where only ψ_BC has support (projected to ``|0⟩``)

    For qubits in region B (intersection of AB and BC), the slice uses ``slice(None)``
    to keep all amplitudes. For qubits in region A (in AB but not in BC), the slice
    uses index 0 to project onto ``|0⟩``.

    Args:
        AB: Tuple of active qubit indices for statevector ψ_AB.
        BC: Tuple of active qubit indices for statevector ψ_BC.

    Returns:
        List of slice objects or integers for indexing the ψ_AB tensor, in
        reversed order to match tensor dimension ordering:

        - ``slice(None)`` for qubits in the overlap region B (in both AB and BC)
        - ``0`` for qubits in region A (in AB but not in BC)

    Note:
        When precomputing slices for overlap ``⟨ψ_AB|ψ_BC⟩``, both directions must be
        computed and stored: one slice for ψ_AB and one for ψ_BC, since the overlap
        is not symmetric when the active qubit sets differ.

    Example:
        >>> # ψ_AB has support on qubits (0, 1, 2), ψ_BC on qubits (1, 2, 3,4)
        >>> # Region A = {0}, Region B = {1, 2}, Region C = {3,4}
        >>> get_slice((0, 1, 2), (1, 2, 3, 4))
        [slice(None, None, None), slice(None, None, None), 0]
        >>> # Qubit 0 (region A) → 0, qubits 1,2 (region B) → slice(None)
    """
    return [(slice(None) if (i in BC) else 0) for i in reversed(AB)]


def sparse_overlap_tensors(svAB: np.ndarray, sliceab, svBC: np.ndarray, slicebc):
    """Compute the overlap ``⟨ψ_AB|ψ_BC⟩`` between statevectors with different support.

    Calculates the inner product between two statevectors by projecting them onto
    their common support region (region B). The Hilbert space is decomposed as:

    - Region A: qubits where only ψ_AB has support → projected to ``|0⟩`` in ψ_AB
    - Region B: qubits where both have support → full overlap computed
    - Region C: qubits where only ψ_BC has support → projected to ``|0⟩`` in ψ_BC

    The slices ``sliceab`` and ``slicebc`` project each statevector onto region B,
    setting amplitudes in regions A and C to their ``|0⟩`` components.

    Args:
        svAB: Statevector tensor ψ_AB reshaped to [2, 2, ..., 2] with dimensions
            corresponding to its active qubits.
        sliceab: Slice for projecting ψ_AB onto region B.
        svBC: Statevector tensor ψ_BC reshaped to [2, 2, ..., 2] with dimensions
            corresponding to its active qubits.
        slicebc: Slice for projecting ψ_BC onto region B.

    Returns:
        Complex number representing the overlap ``⟨ψ_AB|ψ_BC⟩`` computed over the
        common support region B.

    Note:
        This is the core operation for computing QGT matrix entries. The sparse
        tensor approach avoids explicitly constructing full statevectors on the
        entire Hilbert space, significantly reducing memory and computation.
    """
    ab = svAB[*sliceab]
    bc = svBC[*slicebc]
    return np.vdot(ab, bc)


def connected_overlap(svAB, sliceab, svBC, slicebc):
    """Compute the connected overlap ``⟨ψ_AB|ψ_BC⟩ - ⟨ψ_AB|0⟩⟨0|ψ_BC⟩``.

    Bowtie states are expressed in the frame where the variational state is ``|0...0⟩``,
    so subtracting the ``|0...0⟩`` components projects out the global-phase direction.
    This makes every block of the generalized QGT gauge invariant.

    Args:
        svAB: First statevector tensor.
        sliceab: Slice indices for svAB.
        svBC: Second statevector tensor.
        slicebc: Slice indices for svBC.

    Returns:
        Complex number representing the connected overlap.
    """
    return sparse_overlap_tensors(svAB, sliceab, svBC, slicebc) - np.conj(zeroth(svAB)) * zeroth(
        svBC
    )


def factored_overlap(xs, ys):
    """Overlap ``⟨x|y⟩`` of two product states.

    Args:
        xs: Factors of ``|x⟩`` as ``(tensor, labels)``, each tensor already projected onto
            the support of ``|y⟩`` (see :func:`get_slice`). ``labels`` are integers naming
            the remaining axes, one per qubit, shared with ``ys``.
        ys: Factors of ``|y⟩``, projected onto the support of ``|x⟩``.

    Returns:
        The overlap as a complex number.
    """
    # Factors outside the common support are projected to a single amplitude.
    scale = np.prod([np.conj(t) for t, labels in xs if not labels]) * np.prod(
        [t for t, labels in ys if not labels]
    )
    xs = [(t, labels) for t, labels in xs if labels]
    ys = [(t, labels) for t, labels in ys if labels]
    if len(xs) == len(ys) == 1 and xs[0][1] == ys[0][1]:
        return scale * np.vdot(xs[0][0], ys[0][0])
    # Conjugating copies its operand, so conjugate the side with fewer amplitudes.
    if sum(t.size for t, _ in xs) > sum(t.size for t, _ in ys):
        return scale * np.conj(factored_overlap(ys, xs))
    operands = [a for t, labels in xs for a in (np.conj(t), labels)]
    operands += [a for t, labels in ys for a in (t, labels)]
    return scale * np.einsum(*operands, [], optimize=True)


def causal_cones(qc: QuantumCircuit) -> list[int]:
    """Backward causal light cone of every qubit, as a bitmask over qubits.

    Bit ``p`` of ``cones[q]`` is set when some gate path connects qubit ``p`` to the end of
    qubit ``q``. Commutation is ignored, so these contain the light cones of
    :func:`observable_bowtie`.
    """
    cones = [1 << q for q in range(qc.num_qubits)]
    for instruction in reversed(qc.data):
        mask = 0
        for bit in instruction.qubits:
            mask |= 1 << qc.find_bit(bit).index
        if mask & (mask - 1):  # single-qubit gates do not spread a cone
            cones = [c | mask if c & mask else c for c in cones]
    return cones


def term_bowties(
    qc: QuantumCircuit, term: str, indices: list[int], cones: list[int] | None = None
) -> list[tuple[QuantumCircuit, tuple[int, ...]]]:
    r"""Bowties of a Pauli term, split into factors whose light cones are disjoint.

    If :math:`h = h_A h_B` and :math:`U^\dagger h_A U` and :math:`U^\dagger h_B U` act on
    disjoint qubits, then :math:`U^\dagger h U|0\rangle = U^\dagger h_A U|0\rangle \otimes
    U^\dagger h_B U|0\rangle`, so the term needs two small simulations instead of one wide
    one. The Paulis are grouped by their causal light cones (:func:`causal_cones`): groups
    whose cones share a qubit are merged. Each group's bowtie is then built once, so a term
    that does not factorize costs a single light-cone computation.

    Args:
        qc: The parameterized circuit.
        term: Pauli string without identities, ``term[k]`` acting on ``indices[k]``
            (the ``SparsePauliOp.to_sparse_list`` convention).
        indices: Qubits the Paulis act on.
        cones: ``causal_cones(qc)``, to reuse across terms. Computed when omitted.

    Returns:
        ``(bowtie, active_qubits)`` per factor, as :func:`remove_idle_qubits` returns
        them. A single entry when the term does not factorize.
    """
    # ponytail: causal cones only; a term whose cones are disjoint only thanks to
    # commutation is not split. Splitting on commutation-aware cones needs one light cone
    # per Pauli plus a rebuild per merge (+20-50% construction for unsplit terms).
    if cones is None:
        cones = causal_cones(qc)
    groups = [([k], cones[indices[k]]) for k in range(len(term))]
    merged = True
    while merged:
        merged = False
        for a, b in combinations(range(len(groups)), 2):
            if groups[a][1] & groups[b][1]:
                groups[a] = (groups[a][0] + groups[b][0], groups[a][1] | groups[b][1])
                del groups[b]
                merged = True
                break
    return [
        remove_idle_qubits(
            observable_bowtie(qc, "".join(term[k] for k in ks), [indices[k] for k in ks])
        )
        for ks, _ in groups
    ]


def _pair_slices(xs, ys):
    """Project the factors of two tangents onto each other's support.

    Returns ``(index, slice, labels)`` for every factor of both tangents. ``labels`` name
    the remaining axes by position among the common qubits, for :func:`factored_overlap`.
    """
    x_qubits = set().union(*(active for _, active in xs))
    y_qubits = set().union(*(active for _, active in ys))
    label = {q: n for n, q in enumerate(sorted(x_qubits & y_qubits))}

    def project(factors, other):
        return [
            (
                index,
                get_slice(active, other),
                [label[q] for q in reversed(active) if q in other],
            )
            for index, active in factors
        ]

    return project(xs, y_qubits), project(ys, x_qubits)


_SWAP = np.eye(4)[[0, 2, 1, 3]]


def _embed(block_qubits, qubits, matrix):
    """``matrix`` acting on ``qubits``, as an operator on the block's (one or two) qubits."""
    if len(block_qubits) == 1:
        return matrix
    if len(qubits) == 2:
        return matrix if tuple(qubits) == tuple(block_qubits) else _SWAP @ matrix @ _SWAP
    return (
        np.kron(matrix, np.eye(2)) if qubits[0] == block_qubits[0] else np.kron(np.eye(2), matrix)
    )


def fuse_gates(gates):
    """Merge a gate sequence into blocks of at most two qubits, one matrix per block.

    ``gates`` are ``(qubits, matrix)`` with the first qubit the most significant index (quimb's
    convention), in circuit order. A 1-qubit gate is folded into the latest block on its qubit,
    which is valid because no later block touches that qubit. A 2-qubit gate absorbs pending
    1-qubit blocks of its qubits, or joins the latest block if that block acts on the same pair.
    Each 2-qubit block costs one SVD in the MPS, so fewer blocks means a faster simulation.
    """
    blocks = []  # [qubits, matrix]; None marks a block absorbed into a later one
    last = {}  # qubit -> index of the latest block touching it
    for qubits, matrix in gates:
        if len(qubits) == 1:
            (q,) = qubits
            if q in last:
                block = blocks[last[q]]
                block[1] = _embed(block[0], qubits, matrix) @ block[1]
            else:
                last[q] = len(blocks)
                blocks.append([qubits, matrix])
            continue
        a, b = qubits
        ia, ib = last.get(a), last.get(b)
        if ia is not None and ia == ib:  # the latest block acts on exactly this pair
            block = blocks[ia]
            block[1] = _embed(block[0], qubits, matrix) @ block[1]
            continue
        before = np.eye(4, dtype=complex)
        for q, i in ((a, ia), (b, ib)):
            if i is not None and len(blocks[i][0]) == 1:  # pending 1-qubit block: absorb it
                before = _embed(qubits, (q,), blocks[i][1]) @ before
                blocks[i] = None
        last[a] = last[b] = len(blocks)
        blocks.append([qubits, matrix @ before])
    return [(qubits, matrix) for qubits, matrix in filter(None, blocks)]


def mps_simulate(
    circuit: QuantumCircuit, max_bond: int, cutoff: float
) -> tuple[list[np.ndarray], float]:
    """Simulate ``circuit`` from ``|0...0⟩`` as a matrix product state with quimb.

    Args:
        circuit: Bound circuit of 1- and 2-qubit gates. Wider gates (e.g. the
            ``PauliGate`` of a bowtie) are applied through their definition.
        max_bond: Largest bond dimension kept.
        cutoff: Singular values below ``cutoff`` times the largest one are dropped.

    Returns:
        ``(sites, discarded)``: one ``(D_left, 2, D_right)`` array per qubit, site ``k``
        being qubit ``k``, and quimb's estimate of the discarded weight ``1 - F``.
    """
    import quimb.tensor as qtn

    n = circuit.num_qubits
    gates = []

    def collect(op, qubits):
        if op.name == "barrier":
            return
        if len(qubits) > 2:
            for inner in op.definition.data:
                inner_qubits = [qubits[op.definition.find_bit(q).index] for q in inner.qubits]
                collect(inner.operation, inner_qubits)
            return
        # Qiskit matrices are little-endian in their qubits, quimb's big-endian.
        gates.append((tuple(reversed(qubits)), op.to_matrix()))

    for instruction in circuit.data:
        collect(instruction.operation, [circuit.find_bit(q).index for q in instruction.qubits])
    mps = qtn.CircuitMPS(n, max_bond=max_bond, cutoff=cutoff, gate_opts={"cutoff_mode": "rel"})
    for qubits, matrix in fuse_gates(gates):
        mps.apply_gate_raw(matrix, qubits)
    psi = mps.psi
    sites = []
    for k in range(n):
        left = (psi.bond(k - 1, k),) if k > 0 else ()
        right = (psi.bond(k, k + 1),) if k < n - 1 else ()
        site = psi[k].transpose(*left, psi.site_ind(k), *right).data
        sites.append(site.reshape(site.shape[0] if left else 1, 2, site.shape[-1] if right else 1))
    return sites, max(0.0, 1.0 - float(np.real(mps.fidelity_estimate())))


def _pad_sites(sites: list[np.ndarray]) -> np.ndarray:
    """Stack MPS sites as ``(n_sites, D, 2, D)``, zero-padded to one power-of-two bond.

    Uniform shapes let pairs with the same network structure batch together.
    """
    bond = max(max(s.shape[0], s.shape[2]) for s in sites)
    bond = 1 << (bond - 1).bit_length()
    padded = np.zeros((len(sites), bond, 2, bond), dtype=complex)
    for k, s in enumerate(sites):
        padded[k, : s.shape[0], :, : s.shape[2]] = s
    return padded


def _mps_zeroth(sites: list[np.ndarray]) -> complex:
    """``⟨0...0|mps⟩``."""
    v = sites[0][0, 0, :]
    for s in sites[1:]:
        v = v @ s[:, 0, :]
    return v[0]


class BowtieQGT:
    r"""Quantum Geometric Tensor, gradients and variance via light-cone bowties.

    Conventions:
        Let :math:`|\psi(\theta)\rangle = U(\theta)|0\rangle` and
        :math:`H = \sum_j c_j h_j` with Pauli terms :math:`h_j`. Extend the
        parameter tangents :math:`|\partial_i\psi\rangle` with one tangent per
        Hamiltonian term, :math:`-i h_j|\psi\rangle` (the derivative of
        :math:`e^{-i c_j h_j t}` with respect to :math:`c_j t`, i.e. a first-order
        Trotter step appended to the circuit). The *generalized QGT* is the
        connected QGT of all these tangents :math:`\tau_a`:

        .. math::

            \tilde G_{ab} = \langle\tau_a|\tau_b\rangle
                - \langle\tau_a|\psi\rangle\langle\psi|\tau_b\rangle,

        a complex Hermitian matrix of shape ``(N + M, N + M)`` with ``N`` circuit
        parameters and ``M`` non-identity Hamiltonian terms, ordered like
        ``qc.parameters`` and then the terms of ``hamiltonian``. Its blocks give:

        * QGT: :math:`G = \tilde G_{:N,:N}`. Its real part is the Fubini-Study
          metric (the matrix of McLachlan's principle), its imaginary part the Berry
          curvature. Rotations follow Qiskit's convention :math:`e^{-i\theta P/2}`,
          so this matches ``qiskit_algorithms.gradients.ReverseQGT``.
        * McLachlan gradients :math:`\tilde G_{:N,N:}\,c`: its real part is the
          real-time vector :math:`b_i = \mathrm{Im}(\langle\partial_i\psi|H|\psi\rangle
          - \langle\partial_i\psi|\psi\rangle E)`, its imaginary part the
          imaginary-time vector :math:`b_i = -\mathrm{Re}(\langle\partial_i\psi|H|\psi\rangle
          - \langle\partial_i\psi|\psi\rangle E)`, which equals
          :math:`-\tfrac12\,\partial_i E` for Hermitian :math:`H`.
        * Variance: :math:`\mathrm{Var}[H] = c^\dagger \tilde G_{N:,N:}\, c`.

        McLachlan's principle then reads :math:`\mathrm{Re}(G)\,\dot\theta = b`.
        Identity terms of the Hamiltonian have no tangent; they only shift the energy.

    Attributes:
        qc: The parameterized quantum circuit.
        hamiltonian: The Hamiltonian passed at construction.
        coeffs: Coefficients of the non-identity Hamiltonian terms, in bowtie order.
        energy_offset: Sum of the coefficients of identity terms.
        simulator: Aer simulator that runs the bowtie circuits.
        verbosity: Progress reporting level, see :meth:`__init__`.
        bowties: Simulated bowtie circuits: one per parameter, then one per factor of
            each Hamiltonian term (see :func:`term_bowties`).
        factors: For every tangent (parameters, then terms) its factors as
            ``(index into bowties, active qubits)``. A Hamiltonian term whose Paulis
            have disjoint light cones has several factors and its state is their
            tensor product; every other tangent has one.
        active_qubits: Qubits each tangent acts on (the union over its factors).
        non_zero_indices: ``(i, j)`` pairs, ``i >= j``, whose tangents share qubits.
            Every other entry of the generalized QGT is exactly zero.
        slices: For each pair in ``non_zero_indices``, the tensor slices
            ``(slice_i, slice_j)`` projecting each tangent onto the other's support, or
            ``None`` when one of the two is a split term (see ``split_slices``).
        split_slices: For those pairs, keyed by position in ``non_zero_indices``, the
            factors of both tangents as ``(index into bowties, slice, labels)``.
        is_mps: For every bowtie, whether it is simulated as a matrix product state
            (wider than ``mps_threshold``) instead of a statevector.
        last_timings: Seconds spent in the last :meth:`evaluate` call, with keys
            ``"simulation"`` and ``"assembly"``.
        last_discarded_weight: Largest discarded weight ``1 - F`` of any MPS bowtie in
            the last :meth:`evaluate` call (0 without MPS bowties). It bounds how far
            the truncated states are from the exact ones.
        last_term_expectations: Real array of :math:`\langle\psi|h_j|\psi\rangle` for
            every non-identity Hamiltonian term, from the last :meth:`evaluate` call, in
            the order of :attr:`coeffs`. The energy is
            ``energy_offset + last_term_expectations @ coeffs``.
    """

    def __init__(
        self,
        qc: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        simulator: str | AerSimulator = "CPU",
        verbosity: int = 0,
        mps_threshold: int | None = None,
        max_bond: int = 64,
        mps_cutoff: float = 1e-10,
        overlap_device: str = "CPU",
        mps_workers: int = 1,
    ):
        """Build and transpile the bowtie circuits.

        Experimental: bowties wider than ``mps_threshold`` qubits are simulated as matrix product
        states (MPS) with quimb instead of statevectors. The threshold applies to each
        factor of a split Hamiltonian term on its own. Every overlap that involves an MPS
        factor is contracted as a tensor network: pairs whose networks have the same
        structure are stacked and contracted together, with one contraction path found
        per structure and reused on every :meth:`evaluate` call. Overlaps between
        statevectors are computed as without MPS.

        Args:
            qc: Parameterized circuit. Every parameter must be the bare angle of
                exactly one ``rx``, ``ry``, ``rz``, ``rxx``, ``ryy`` or ``rzz`` gate.
            hamiltonian: Hamiltonian as a ``SparsePauliOp``. Identity terms are
                allowed and only shift the energy.
            simulator: ``"CPU"`` (default) or ``"GPU"`` for a default statevector
                ``AerSimulator`` on that device. For full control (precision,
                threads, ...) pass a noiseless statevector ``AerSimulator`` instead,
                e.g. ``AerSimulator(method="statevector", max_parallel_threads=8)``.
            verbosity: 0 is silent. 1 shows progress bars while building the
                bowties and prints the distribution of light-cone widths. 2 also
                reports progress and timings on every :meth:`evaluate` call.
            mps_threshold: Bowtie factors on more than this many qubits are simulated as
                MPS (needs ``quimb``: ``pip install BowtieQuantumGeometricTensor[mps]``).
                ``None`` (default) simulates every bowtie as a statevector.
            max_bond: Largest MPS bond dimension kept.
            mps_cutoff: MPS singular values below ``mps_cutoff`` times the largest one
                are dropped. ``0`` keeps every singular value up to ``max_bond``.
            overlap_device: ``"CPU"`` (default) or ``"GPU"`` for where the tensor-network
                overlaps are contracted. ``"GPU"`` needs CuPy.
            mps_workers: Processes that build the MPS bowties in parallel. Each runs its own
                BLAS, so set ``OMP_NUM_THREADS=1`` (or similar) when using several.

        Raises:
            ValueError: If the circuit is not supported (see
                :func:`~bowtie_qgt.bowtie_circuits.validate_circuit`), the device is
                not ``"CPU"`` or ``"GPU"``, or the simulator is not a noiseless
                statevector simulator.

        Warns:
            UserWarning: If the Hamiltonian is a multiple of the identity.
        """
        validate_circuit(qc)
        self.qc = qc
        self.hamiltonian = hamiltonian
        self.verbosity = verbosity
        if isinstance(simulator, str):
            if simulator not in ("CPU", "GPU"):
                raise ValueError(
                    f"simulator must be 'CPU', 'GPU' or an AerSimulator, got {simulator!r}"
                )
            simulator = AerSimulator(method="statevector", device=simulator)
        self.simulator = simulator
        if self.simulator.options.method != "statevector" or self.simulator.options.noise_model:
            raise ValueError(
                "The simulator must be a noiseless AerSimulator with method='statevector'."
            )
        if overlap_device not in ("CPU", "GPU"):
            raise ValueError(f"overlap_device must be 'CPU' or 'GPU', got {overlap_device!r}")
        self.max_bond, self.mps_cutoff = max_bond, mps_cutoff
        self.overlap_device = overlap_device
        self.mps_workers, self._pool = mps_workers, None
        self.last_timings: dict[str, float] = {}
        self.last_discarded_weight = 0.0
        show_progress = verbosity >= 1

        terms = hamiltonian.to_sparse_list()
        self.energy_offset = sum(coeff for term, _, coeff in terms if not term)
        terms = [(term, indices, coeff) for term, indices, coeff in terms if term]
        if not terms:
            warnings.warn(
                "Trivial Hamiltonian: it is a multiple of the identity, so its gradient "
                "and variance vanish and the bowtie method has nothing to compute.",
                stacklevel=2,
            )
        self.coeffs = np.array([coeff for _, _, coeff in terms], dtype=complex)

        # Lower gates Aer cannot run natively (e.g. QFTGate) once, up front: bowties only
        # add a PauliGate, which Aer runs. Level 0 keeps the parameterized rotations as-is.
        # Basis gates rather than the simulator target, whose qubit cap (set by memory)
        # would reject circuits wider than any single bowtie.
        basis = set(self.simulator.target.operation_names) & set(get_standard_gate_name_mapping())
        qc = transpile(qc, basis_gates=list(basis), optimization_level=0)
        dag = circuit_to_dag(qc)
        parameter_bowties = [
            remove_idle_qubits(parameter_bowtie(copy(dag), p))
            for p in tqdm(qc.parameters, "Parameter bowties", disable=not show_progress)
        ]
        cones = causal_cones(qc)
        hamiltonian_bowties = [
            term_bowties(qc, term, indices, cones)
            for term, indices, _ in tqdm(terms, "Hamiltonian bowties", disable=not show_progress)
        ]
        if show_progress:
            for name, bowties in [
                ("Parameter", parameter_bowties),
                ("Hamiltonian", [f for fs in hamiltonian_bowties for f in fs]),
            ]:
                widths = Counter(len(active) for _, active in bowties)
                print(f"{name} bowtie widths (qubits: count): {dict(sorted(widths.items()))}")
            split = sum(len(fs) > 1 for fs in hamiltonian_bowties)
            print(f"Hamiltonian terms split into disjoint factors: {split} of {len(terms)}")

        tangents = [[bowtie] for bowtie in parameter_bowties] + hamiltonian_bowties
        bowties = [f for fs in tangents for f in fs]
        self.factors, k = [], 0
        for fs in tangents:
            self.factors.append([(k + m, active) for m, (_, active) in enumerate(fs)])
            k += len(fs)
        self.active_qubits = [
            tuple(sorted(set().union(*(active for _, active in fs)))) for fs in self.factors
        ]
        self.is_mps = [mps_threshold is not None and len(a) > mps_threshold for _, a in bowties]
        for (bw, _), mps in zip(bowties, self.is_mps):
            if not mps:
                bw.save_statevector()
        self.bowties = [bw for bw, _ in bowties]
        if any(self.is_mps):
            try:
                import cotengra  # noqa: F401
                import quimb  # noqa: F401
            except ImportError as error:
                raise ImportError(
                    "MPS bowties need quimb: pip install BowtieQuantumGeometricTensor[mps]"
                ) from error
            if show_progress:
                print(f"Bowties simulated as MPS: {sum(self.is_mps)} of {len(self.is_mps)}")

        # Tangents on disjoint qubits have a vanishing connected overlap, so skip them.
        self.non_zero_indices = [
            (i, j)
            for i, j in product(range(len(self.active_qubits)), repeat=2)
            if i >= j and set(self.active_qubits[i]).intersection(self.active_qubits[j])
        ]
        # Pairs with an MPS factor are contracted as tensor networks (_networks); pairs of
        # single-factor tangents keep a plain (slice_i, slice_j); pairs with a split term
        # get the factors of both sides instead (slices entry None).
        has_mps = [any(self.is_mps[b] for b, _ in fs) for fs in self.factors]
        # ponytail: one operand list per pair, kept for the whole run; build them per group
        # on the fly if memory gets tight (millions of pairs).
        self._networks, self._structures = {}, {}
        self.slices, self.split_slices = [], {}
        for k, (i, j) in enumerate(self.non_zero_indices):
            if has_mps[i] or has_mps[j]:
                self.slices.append(None)
                inputs, operands, scalars = self._network(i, j)
                structure = self._structures.setdefault(inputs, len(self._structures))
                self._networks[k] = (structure, operands, scalars)
            elif len(self.factors[i]) == len(self.factors[j]) == 1:
                a_i, a_j = self.active_qubits[i], self.active_qubits[j]
                self.slices.append((get_slice(a_i, a_j), get_slice(a_j, a_i)))
            else:
                self.slices.append(None)
                self.split_slices[k] = _pair_slices(self.factors[i], self.factors[j])
        # Parameter tangents are -i/2 times their bowtie state (Qiskit rotations are
        # exp(-i θ P / 2)); Hamiltonian tangents are -i times theirs. The phases cancel
        # in every overlap, leaving a real rescaling.
        self._scale = np.concatenate([np.full(qc.num_parameters, 0.5), np.ones(len(terms))])
        self._paths = {}  # contraction path per (structure, MPS bonds)

    def _network(self, i: int, j: int):
        """Tensor network of ``⟨tangent_i|tangent_j⟩``, independent of the parameter values.

        Returns ``(inputs, operands, scalars)``. ``inputs`` holds the index labels of every
        operand: shared qubits are ``0..S-1`` by position, so pairs with the same structure
        get the same labels. An operand is ``(conj, bowtie, slice)`` for a statevector
        factor projected onto the other support, or ``(conj, bowtie, site, capped)`` for an
        MPS site, ``capped`` meaning projected onto ``|0⟩``. ``scalars`` lists the
        ``(conj, bowtie)`` factors without shared qubits: they only contribute their
        ``|0...0⟩`` amplitude.
        """
        x_qubits, y_qubits = set(self.active_qubits[i]), set(self.active_qubits[j])
        shared = {q: n for n, q in enumerate(sorted(x_qubits & y_qubits))}
        bonds = count(len(shared))
        inputs, operands, scalars = [], [], []
        for conj, factors, other in (
            (True, self.factors[i], y_qubits),
            (False, self.factors[j], x_qubits),
        ):
            for b, active in factors:
                if not other.intersection(active):
                    scalars.append((conj, b))
                elif not self.is_mps[b]:
                    operands.append((conj, b, tuple(get_slice(active, other))))
                    inputs.append(tuple(shared[q] for q in reversed(active) if q in other))
                else:
                    left = next(bonds)
                    for k, q in enumerate(active):
                        right = next(bonds)
                        capped = q not in other
                        operands.append((conj, b, k, capped))
                        inputs.append((left, right) if capped else (left, shared[q], right))
                        left = right
        n_bra = sum(op[0] for op in operands)  # same labels, different split: other structure
        return (tuple(inputs), n_bra), operands, scalars

    def _contract_networks(self, svs, mps, zeros_b):
        """Values of every pair in ``_networks``, batched by structure and bond sizes."""
        import cotengra as ctg

        if self.overlap_device == "GPU":
            import cupy as xp
        else:
            xp = np
        svs = {b: xp.asarray(t) for b, t in svs.items()}
        padded = {b: xp.asarray(_pad_sites(sites)) for b, sites in mps.items()}
        inputs_of = {s: inputs for (inputs, _), s in self._structures.items()}

        def operand(op):
            if len(op) == 3:
                return svs[op[1]][op[2]]
            site = padded[op[1]][op[2]]
            return site[:, 0, :] if op[3] else site

        groups = defaultdict(list)
        for k, (structure, operands, _) in self._networks.items():
            bonds = tuple(padded[op[1]].shape[1] for op in operands if len(op) == 4 and op[2] == 0)
            groups[structure, bonds].append(k)
        values = {}
        for key, ks in groups.items():
            inputs = inputs_of[key[0]]
            first = [operand(op) for op in self._networks[ks[0]][1]]
            size = {i: d for a, inp in zip(first, inputs) for i, d in zip(inp, a.shape)}
            if key not in self._paths:
                # ponytail: cotengra's "auto" preset; a hyper-optimizer finds better paths
                # for big networks, at ~0.1-1 s per structure.
                tree = ctg.array_contract_tree(inputs, (), size, optimize="auto")
                self._paths[key] = tree.get_path()
            batch = max(size, default=-1) + 1  # a label no operand uses
            pair_bytes = 16 * sum(a.size for a in first)
            step = max(1, (256 << 20) // pair_bytes)  # stacked operands of one chunk <= 256 MiB
            for c in range(0, len(ks), step):
                chunk = ks[c : c + step]
                arrays = []
                for t, op in enumerate(self._networks[ks[0]][1]):
                    a = xp.stack([operand(self._networks[k][1][t]) for k in chunk])
                    arrays.append(a.conj() if op[0] else a)
                out = ctg.array_contract(
                    arrays,
                    [(batch, *inp) for inp in inputs],
                    (batch,),
                    size_dict={**size, batch: len(chunk)},
                    optimize=self._paths[key],
                )
                out = out.get() if xp is not np else out
                for k, v in zip(chunk, out):
                    scalars = self._networks[k][2]
                    scale = np.prod(
                        [np.conj(zeros_b[b]) if bra else zeros_b[b] for bra, b in scalars]
                    )
                    values[k] = scale * v
        return values

    def evaluate(
        self, parameter_values: Mapping[Parameter, float] | Sequence[float]
    ) -> tuple[np.ndarray, float | complex]:
        r"""Compute the generalized QGT and the energy at the given parameters.

        Args:
            parameter_values: Values for every circuit parameter, either as a
                sequence ordered like ``qc.parameters`` or as any mapping that
                ``QuantumCircuit.assign_parameters`` accepts (``Parameter``,
                ``ParameterVector`` or parameter-name keys).

        Returns:
            ``(generalized_qgt, energy)``. ``generalized_qgt`` is the complex
            ``(N + M, N + M)`` matrix described in :class:`BowtieQGT`; pass it to the
            ``extract_*`` methods. ``energy`` is :math:`\langle\psi|H|\psi\rangle`,
            a float when the Hamiltonian is Hermitian (real coefficients).

        Raises:
            ValueError: If a circuit parameter has no value.
        """
        if not isinstance(parameter_values, Mapping):
            parameter_values = list(parameter_values)
            if len(parameter_values) != self.qc.num_parameters:
                raise ValueError(
                    f"Expected {self.qc.num_parameters} parameter values, "
                    f"got {len(parameter_values)}."
                )
        # Let Qiskit resolve the keys (Parameter, ParameterVector, names) once.
        missing = self.qc.assign_parameters(parameter_values, strict=False).parameters
        if missing:
            raise ValueError(f"Missing values for parameters: {[p.name for p in missing]}")
        if not isinstance(parameter_values, Mapping):
            parameter_values = dict(zip(self.qc.parameters, parameter_values))

        start = perf_counter()
        bound = [bw.assign_parameters(parameter_values, strict=False) for bw in self.bowties]
        sv_index = [b for b, mps in enumerate(self.is_mps) if not mps]
        sv_bound = [bound[b] for b in sv_index]
        results = self.simulator.run(sv_bound).result().results if sv_bound else []
        widths = [len(active) for fs in self.factors for _, active in fs]
        # Reshaping the statevectors allows for faster computation of sparse overlaps
        tensors: list = [None] * len(self.bowties)
        for b, result in zip(sv_index, results):
            tensors[b] = np.reshape(result.data.statevector.data, [2] * widths[b])
        mps_index = [int(b) for b in np.flatnonzero(self.is_mps)]
        args = ([bound[b] for b in mps_index], repeat(self.max_bond), repeat(self.mps_cutoff))
        if self.mps_workers > 1 and len(mps_index) > 1:
            if self._pool is None:  # kept for later calls: workers import quimb once
                context = multiprocessing.get_context("forkserver")  # no inherited CUDA state
                self._pool = ProcessPoolExecutor(self.mps_workers, mp_context=context)
            built = list(self._pool.map(mps_simulate, *args, chunksize=4))
        else:
            built = list(map(mps_simulate, *args))
        mps = {b: sites for b, (sites, _) in zip(mps_index, built)}
        self.last_discarded_weight = max([0.0] + [d for _, d in built])
        zeros_b = [_mps_zeroth(mps[b]) if b in mps else zeroth(t) for b, t in enumerate(tensors)]
        # <0|tangent>: the product of the |0...0> amplitudes of its factors.
        zeros = np.array([np.prod([zeros_b[k] for k, _ in fs]) for fs in self.factors])
        simulated = perf_counter()
        networks = {}
        if self._networks:
            svs = {b: t for b, t in enumerate(tensors) if t is not None}
            networks = self._contract_networks(svs, mps, zeros_b)

        generalized_qgt = np.zeros([len(self.factors)] * 2, dtype=complex)
        pairs = tqdm(
            list(zip(self.non_zero_indices, self.slices)),
            "Generalized QGT",
            disable=self.verbosity < 2,
        )
        first = [fs[0][0] for fs in self.factors]  # bowtie of a single-factor tangent
        for k, ((i, j), pair) in enumerate(pairs):
            if k in networks:
                value = networks[k] - np.conj(zeros[i]) * zeros[j]
            elif pair is not None:
                slice_i, slice_j = pair
                value = connected_overlap(tensors[first[i]], slice_i, tensors[first[j]], slice_j)
            else:
                xs, ys = self.split_slices[k]
                value = (
                    factored_overlap(
                        [(tensors[f][*sl], labels) for f, sl, labels in xs],
                        [(tensors[f][*sl], labels) for f, sl, labels in ys],
                    )
                    - np.conj(zeros[i]) * zeros[j]
                )
            generalized_qgt[i, j] = value
        # Only the lower triangle was computed; fill the upper one by Hermiticity.
        generalized_qgt += np.tril(generalized_qgt, -1).conj().T
        generalized_qgt *= np.outer(self._scale, self._scale)

        n = self.qc.num_parameters
        # Pauli terms are Hermitian, so their expectation values are real.
        self.last_term_expectations = zeros[n:].real
        energy = self.energy_offset + self.last_term_expectations @ self.coeffs
        if np.allclose(self.coeffs.imag, 0) and np.isclose(np.imag(self.energy_offset), 0):
            energy = float(np.real(energy))
        self.last_timings = {
            "simulation": simulated - start,
            "assembly": perf_counter() - simulated,
        }
        if self.verbosity >= 2:
            print(
                f"Simulation {self.last_timings['simulation']:.3f}s, "
                f"assembly {self.last_timings['assembly']:.3f}s"
            )
        return generalized_qgt, energy

    def extract_qgt(self, generalized_qgt: np.ndarray, part: str = "real") -> np.ndarray:
        """Extract the ``(N, N)`` QGT block.

        Args:
            generalized_qgt: Matrix returned by :meth:`evaluate`.
            part: ``"real"`` (default) for the Fubini-Study metric, which is what
                McLachlan's variational principle uses for both real and imaginary
                time. ``"imag"`` for the Berry curvature, ``"complex"`` for the full
                QGT, as used by other variational principles.

        Returns:
            The requested part of the QGT.
        """
        qgt = generalized_qgt[: self.qc.num_parameters, : self.qc.num_parameters]
        return _part(qgt, part)

    def extract_gradient(self, generalized_qgt: np.ndarray, which: str) -> np.ndarray:
        r"""Extract McLachlan's right-hand side ``b``, so that ``Re(G) θ̇ = b``.

        Args:
            generalized_qgt: Matrix returned by :meth:`evaluate`.
            which: ``"real_time"`` for :math:`e^{-iHt}` (VarQRTE) or ``"imag_time"``
                for :math:`e^{-H\tau}` (VarQITE). For Hermitian ``H`` the
                imaginary-time vector is :math:`-\tfrac12\nabla_\theta E`.

        Returns:
            Real array of shape ``(N,)``.
        """
        n = self.qc.num_parameters
        mixed = generalized_qgt[:n, n:] @ self.coeffs
        if which == "real_time":
            return mixed.real
        if which == "imag_time":
            return mixed.imag
        raise ValueError(f"which must be 'real_time' or 'imag_time', got {which!r}")

    def extract_variance(self, generalized_qgt: np.ndarray) -> float:
        r"""Extract the energy variance :math:`\langle H^2\rangle - \langle H\rangle^2`.

        Args:
            generalized_qgt: Matrix returned by :meth:`evaluate`.

        Returns:
            The variance. It vanishes exactly on eigenstates of ``H``.
        """
        n = self.qc.num_parameters
        return float(np.real(self.coeffs.conj() @ generalized_qgt[n:, n:] @ self.coeffs))


def _part(matrix: np.ndarray, part: str) -> np.ndarray:
    if part == "real":
        return matrix.real
    if part == "imag":
        return matrix.imag
    if part == "complex":
        return matrix
    raise ValueError(f"part must be 'real', 'imag' or 'complex', got {part!r}")
