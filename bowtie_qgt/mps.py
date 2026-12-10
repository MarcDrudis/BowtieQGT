# SPDX-License-Identifier: Apache-2.0
# (C) Copyright IBM 2025.

"""Matrix product states (MPS) of bowtie circuits. Experimental; needs quimb.

A bowtie MPS is a chain of sites ``(D_left, 2, D_right)``. The chain order is free: overlaps are
contracted as tensor networks whose indices are labelled by qubit (see
:mod:`bowtie_qgt.networks`), so each bowtie uses the order that makes its own simulation
cheapest (:func:`chain_order`).
"""

import numpy as np
from qiskit import QuantumCircuit

_SWAP = np.eye(4)[[0, 2, 1, 3]]


def circuit_gates(circuit: QuantumCircuit) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """The gates of a bound circuit as ``(qubits, matrix)``, in circuit order.

    The first qubit is the most significant index of the matrix (quimb's convention; Qiskit's
    is the reverse). Gates on more than two qubits, such as the ``PauliGate`` of a bowtie, are
    replaced by their definition.
    """
    gates = []

    def collect(op, qubits):
        if op.name == "barrier":
            return
        if len(qubits) > 2:
            for inner in op.definition.data:
                inner_qubits = [qubits[op.definition.find_bit(q).index] for q in inner.qubits]
                collect(inner.operation, inner_qubits)
            return
        gates.append((tuple(reversed(qubits)), op.to_matrix()))

    for instruction in circuit.data:
        collect(instruction.operation, [circuit.find_bit(q).index for q in instruction.qubits])
    return gates


def _embed(block_qubits, qubits, matrix):
    """``matrix`` acting on ``qubits``, as an operator on the block's (one or two) qubits."""
    if len(block_qubits) == 1:
        return matrix
    if len(qubits) == 2:
        return matrix if tuple(qubits) == tuple(block_qubits) else _SWAP @ matrix @ _SWAP
    if qubits[0] == block_qubits[0]:
        return np.kron(matrix, np.eye(2))
    return np.kron(np.eye(2), matrix)


def fuse_gates(gates):
    """Merge a gate sequence into blocks of at most two qubits, one matrix per block.

    ``gates`` are ``(qubits, matrix)`` as :func:`circuit_gates` returns them. A 1-qubit gate is
    folded into the latest block on its qubit, which is valid because no later block touches
    that qubit. A 2-qubit gate absorbs pending 1-qubit blocks of its qubits, or joins the latest
    block if that block acts on the same pair. Each 2-qubit block costs one SVD in the MPS.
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


def swap_distance(pairs: np.ndarray, order) -> int:
    """SWAPs an MPS needs per sweep to apply the 2-qubit gates ``pairs`` (shape ``(G, 2)``)
    with the qubits in chain ``order``: ``|position(a) - position(b)| - 1`` per gate."""
    position = np.empty(len(order), dtype=int)
    position[list(order)] = np.arange(len(order))
    return int(np.sum(np.abs(position[pairs[:, 0]] - position[pairs[:, 1]]) - 1))


def chain_order(circuit: QuantumCircuit) -> tuple[int, ...]:
    """Chain order of the circuit's qubits that keeps 2-qubit gates short.

    Long-range gates are applied through chains of SWAPs, which dominate the simulation time on
    2D layouts. A reverse Cuthill-McKee ordering of the gate graph, which keeps connected qubits
    close, replaces the qubit order when it needs fewer SWAPs.

    Returns:
        ``order[k]``: the circuit qubit at chain position ``k``.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n = circuit.num_qubits
    pairs = np.array(
        [[circuit.find_bit(q).index for q in i.qubits] for i in circuit.data if len(i.qubits) == 2],
        dtype=int,
    ).reshape(-1, 2)
    identity = tuple(range(n))
    if not len(pairs):
        return identity
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    rcm = tuple(int(q) for q in reverse_cuthill_mckee(graph + graph.T, symmetric_mode=True))
    return min(identity, rcm, key=lambda order: swap_distance(pairs, order))


def mps_simulate(
    circuit: QuantumCircuit, max_bond: int, cutoff: float, order=None
) -> tuple[list[np.ndarray], float]:
    """Simulate a bound circuit from ``|0...0⟩`` as an MPS with quimb, after :func:`fuse_gates`.

    Args:
        circuit: Bound circuit.
        max_bond: Largest bond dimension kept.
        cutoff: Singular values below ``cutoff`` times the largest one are dropped.
        order: Chain order (``order[k]`` is the circuit qubit at site ``k``); qubit order if
            omitted.

    Returns:
        ``(sites, discarded)``: one ``(D_left, 2, D_right)`` array per chain position and
        quimb's estimate of the discarded weight ``1 - F``.
    """
    import quimb.tensor as qtn

    n = circuit.num_qubits
    position = np.arange(n) if order is None else np.argsort(order)
    gates = [(tuple(int(position[q]) for q in qs), m) for qs, m in circuit_gates(circuit)]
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


def zeroth(sites: list[np.ndarray]) -> complex:
    """``⟨0...0|mps⟩``."""
    v = sites[0][0, 0, :]
    for site in sites[1:]:
        v = v @ site[:, 0, :]
    return v[0]


def padded_bond(sites: list[np.ndarray]) -> int:
    """The largest bond of an MPS, rounded up to a power of two.

    Every site of a bowtie is padded to this bond so that pairs batch together; powers of two
    keep the number of distinct shapes, and so of batches, small.
    """
    bond = max(max(s.shape[0], s.shape[2]) for s in sites)
    return 1 << (bond - 1).bit_length()


def pad(sites: list[np.ndarray], bond: int) -> np.ndarray:
    """Sites as one ``(n, bond, 2, bond)`` array, zero-padded."""
    padded = np.zeros((len(sites), bond, 2, bond), dtype=complex)
    for k, s in enumerate(sites):
        padded[k, : s.shape[0], :, : s.shape[2]] = s
    return padded


def boundaries(padded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``⟨0|``-projected ends of a padded MPS, for every cut of the chain.

    Returns ``(left, right)``, both ``(n + 1, bond)``: ``left[m]`` contracts sites ``0..m-1``
    projected onto ``|0⟩``, ``right[m]`` sites ``m..n-1``. An overlap that shares only sites
    ``first..last`` of this MPS uses ``left[first]`` and ``right[last + 1]`` instead of the
    projected sites outside that range, so these are computed once per bowtie, not per pair.
    """
    n, bond = padded.shape[:2]
    left = np.zeros((n + 1, bond), dtype=complex)
    right = np.zeros((n + 1, bond), dtype=complex)
    left[0, 0] = right[n, 0] = 1.0
    projected = padded[:, :, 0, :]
    for m in range(n):
        left[m + 1] = left[m] @ projected[m]
        right[n - 1 - m] = projected[n - 1 - m] @ right[n - m]
    return left, right
