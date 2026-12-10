# SPDX-License-Identifier: Apache-2.0
# (C) Copyright IBM 2025.

"""Regression tests for input validation and edge cases of BowtieQGT."""

import unittest
import warnings
from unittest import mock

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import PauliGate, QFTGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from bowtie_qgt import bowtieqgt
from bowtie_qgt.bowtie_circuits import observable_bowtie, remove_idle_qubits
from bowtie_qgt.bowtieqgt import BowtieQGT
from bowtie_qgt.mps import fuse_gates

OBS = SparsePauliOp.from_list([("ZI", 1.0), ("IX", 0.5)])
OBS3 = SparsePauliOp.from_list([("ZZI", 1.0), ("IXX", 0.5)])


class TestValidation(unittest.TestCase):
    """Construction-time validation of the circuit."""

    def test_parameter_in_two_gates(self):
        a = Parameter("a")
        qc = QuantumCircuit(2)
        qc.ry(a, 0)
        qc.rx(a, 1)
        with self.assertRaisesRegex(ValueError, "more than one gate"):
            BowtieQGT(qc, OBS)

    def test_parameter_expression(self):
        a = Parameter("a")
        qc = QuantumCircuit(2)
        qc.ry(2 * a, 0)
        with self.assertRaisesRegex(ValueError, "expressions are not supported"):
            BowtieQGT(qc, OBS)

    def test_unsupported_parameterized_gate(self):
        a = Parameter("a")
        qc = QuantumCircuit(2)
        qc.p(a, 0)
        with self.assertRaisesRegex(ValueError, "'p' is not supported.*rx, ry, rz"):
            BowtieQGT(qc, OBS)

    def test_classical_bits(self):
        qc = QuantumCircuit(2, 1)
        qc.ry(Parameter("a"), 0)
        with self.assertRaisesRegex(ValueError, "classical bits"):
            BowtieQGT(qc, OBS)

    def test_control_flow(self):
        a = Parameter("a")
        qc = QuantumCircuit(2)
        qc.ry(a, 0)
        with qc.box():
            qc.rx(Parameter("b"), 1)
        with self.assertRaisesRegex(ValueError, "Control-flow operation 'box'"):
            BowtieQGT(qc, OBS)

    def test_parameterized_global_phase(self):
        qc = QuantumCircuit(2)
        qc.ry(Parameter("a"), 0)
        qc.global_phase = Parameter("b")
        with self.assertRaisesRegex(ValueError, "global phase"):
            BowtieQGT(qc, OBS)

    def test_simulator_must_be_noiseless_statevector(self):
        qc = QuantumCircuit(2)
        qc.ry(Parameter("a"), 0)
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(depolarizing_error(0.05, 1), ["ry"])
        for simulator in [
            AerSimulator(method="density_matrix"),
            AerSimulator(method="statevector", noise_model=noise),
        ]:
            with self.assertRaisesRegex(ValueError, "noiseless AerSimulator"):
                BowtieQGT(qc, OBS, simulator=simulator)

    def test_simulator_device_string(self):
        qc = QuantumCircuit(2)
        qc.ry(Parameter("a"), 0)
        self.assertEqual(BowtieQGT(qc, OBS).simulator.options.device, "CPU")
        self.assertEqual(BowtieQGT(qc, OBS, simulator="CPU").simulator.options.device, "CPU")
        with self.assertRaisesRegex(ValueError, "'CPU', 'GPU' or an AerSimulator"):
            BowtieQGT(qc, OBS, simulator="cpu")

    def test_non_native_gate_is_transpiled(self):
        """A gate Aer cannot run natively must still work (the circuit is transpiled)."""
        a = Parameter("a")
        qc = QuantumCircuit(2)
        qc.ry(a, 0)
        qc.append(QFTGate(2), [0, 1])
        _, energy = BowtieQGT(qc, OBS).evaluate({a: 0.3})
        expected = Statevector(qc.assign_parameters({a: 0.3})).expectation_value(OBS)
        self.assertAlmostEqual(energy, expected.real)

    def test_circuit_wider_than_simulator(self):
        """Only bowties must fit in the simulator, not the full circuit."""
        a = Parameter("a")
        qc = QuantumCircuit(64)
        qc.ry(a, 0)
        qc.append(QFTGate(2), [62, 63])  # forces the transpile path
        hamiltonian = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], 64)
        _, energy = BowtieQGT(qc, hamiltonian).evaluate({a: 0.3})
        self.assertAlmostEqual(energy, np.cos(0.3))


def _exact(qc, hamiltonian, values):
    """Energy and variance from the full statevector."""
    state = Statevector(qc.assign_parameters(values))
    energy = state.expectation_value(hamiltonian).real
    variance = state.expectation_value((hamiltonian @ hamiltonian).simplify()).real - energy**2
    return energy, variance


class TestEdgeCases(unittest.TestCase):
    """Cases the reference suite does not exercise."""

    def setUp(self):
        params = ParameterVector("p", 3)
        self.qc = QuantumCircuit(3)
        self.qc.ry(params[0], 0)
        self.qc.ry(params[1], 1)
        self.qc.rx(params[2], 2)
        self.values = [0.4, 0.7, -0.3]

    def test_variance_with_disjoint_light_cones(self):
        """Bowties on disjoint qubits are skipped; the variance must still be exact."""
        hamiltonian = SparsePauliOp.from_list([("IIZ", 1.0), ("IZI", 1.0), ("ZII", 0.5)])
        bowtie = BowtieQGT(self.qc, hamiltonian)
        generalized_qgt, energy = bowtie.evaluate(self.values)
        expected_energy, expected_variance = _exact(self.qc, hamiltonian, self.values)
        self.assertAlmostEqual(energy, expected_energy)
        self.assertAlmostEqual(bowtie.extract_variance(generalized_qgt), expected_variance)

    def test_identity_terms_shift_energy_only(self):
        traceless = SparsePauliOp.from_list([("IIZ", 1.0), ("XXI", 0.5)])
        shifted = SparsePauliOp.from_list([("IIZ", 1.0), ("III", 2.0), ("XXI", 0.5), ("III", -0.5)])
        g_traceless, e_traceless = BowtieQGT(self.qc, traceless).evaluate(self.values)
        bowtie = BowtieQGT(self.qc, shifted)
        g_shifted, e_shifted = bowtie.evaluate(self.values)
        self.assertAlmostEqual(e_shifted, e_traceless + 1.5)
        self.assertAlmostEqual(e_shifted, _exact(self.qc, shifted, self.values)[0])
        np.testing.assert_allclose(g_shifted, g_traceless, atol=1e-12)

    def test_trivial_hamiltonian_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bowtie = BowtieQGT(self.qc, SparsePauliOp("III", 3.0))
        self.assertTrue(any("Trivial Hamiltonian" in str(w.message) for w in caught))
        generalized_qgt, energy = bowtie.evaluate(self.values)
        self.assertAlmostEqual(energy, 3.0)
        np.testing.assert_array_equal(bowtie.extract_gradient(generalized_qgt, "real_time"), 0)
        self.assertEqual(bowtie.extract_variance(generalized_qgt), 0)

    def test_parameter_value_formats(self):
        """Sequences and every key style assign_parameters accepts give the same result."""
        params = ParameterVector("v", 2)
        qc = QuantumCircuit(2)
        qc.ry(params[0], 0)
        qc.rx(params[1], 1)
        bowtie = BowtieQGT(qc, OBS)
        expected = bowtie.evaluate([0.1, 0.2])[1]
        for values in (
            {params: [0.1, 0.2]},
            {"v[0]": 0.1, "v[1]": 0.2},
            dict(zip(params, [0.1, 0.2])),
        ):
            self.assertAlmostEqual(bowtie.evaluate(values)[1], expected)
        with self.assertRaisesRegex(ValueError, "Expected 2 parameter values"):
            bowtie.evaluate([0.1])

    def test_no_bowties(self):
        """No parameters and a trivial Hamiltonian: nothing to simulate."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bowtie = BowtieQGT(QuantumCircuit(2), SparsePauliOp("II", 1.5))
        generalized_qgt, energy = bowtie.evaluate([])
        self.assertEqual(generalized_qgt.shape, (0, 0))
        self.assertAlmostEqual(energy, 1.5)

    def test_missing_parameter_value(self):
        bowtie = BowtieQGT(self.qc, OBS3)
        with self.assertRaisesRegex(ValueError, "Missing values"):
            bowtie.evaluate({self.qc.parameters[0]: 0.1})

    def test_invalid_choices(self):
        bowtie = BowtieQGT(self.qc, OBS3)
        generalized_qgt, _ = bowtie.evaluate(self.values)
        with self.assertRaisesRegex(ValueError, "which"):
            bowtie.extract_gradient(generalized_qgt, which="real")
        with self.assertRaisesRegex(ValueError, "part"):
            bowtie.extract_qgt(generalized_qgt, part="abs")

    def test_timings_recorded(self):
        bowtie = BowtieQGT(self.qc, OBS3)
        bowtie.evaluate(self.values)
        self.assertEqual(set(bowtie.last_timings), {"simulation", "assembly"})


class TestDisjointLightCones(unittest.TestCase):
    """Terms whose Paulis have disjoint light cones are simulated as product states."""

    def setUp(self):
        n = 6
        params = iter(ParameterVector("p", 5 * n))
        self.qc = QuantumCircuit(n)
        for q in range(n):
            self.qc.ry(next(params), q)
            self.qc.rz(next(params), q)
        for q in range(0, n, 2):
            self.qc.rzz(next(params), q, q + 1)
        for q in range(n):
            self.qc.ry(next(params), q)
        self.values = np.random.default_rng(1).uniform(-np.pi, np.pi, self.qc.num_parameters)
        self.hamiltonian = SparsePauliOp.from_sparse_list(
            [
                ("ZZ", [0, 5], 1.0),  # cones {0,1} and {4,5}: two factors
                ("XZ", [1, 2], -0.7),  # {0,1} and {2,3}: two factors
                ("XYZ", [0, 2, 4], 0.3),  # three factors
                ("ZZ", [0, 1], 0.5),  # one shared cone: not split
                ("XY", [0, 1], 0.4),  # mixed Paulis on a shared cone
                ("Y", [3], 0.2),
            ],
            num_qubits=6,
        )

    def test_matches_unsplit_bowties(self):
        bowtie = BowtieQGT(self.qc, self.hamiltonian)
        n = self.qc.num_parameters
        self.assertEqual([len(f) for f in bowtie.factors[n:]], [2, 2, 3, 1, 1, 1])
        generalized_qgt, energy = bowtie.evaluate(self.values)

        def unsplit(qc, term, indices, cones=None):
            return [remove_idle_qubits(observable_bowtie(qc, term, indices))]

        with mock.patch.object(bowtieqgt, "term_bowties", unsplit):
            reference = BowtieQGT(self.qc, self.hamiltonian)
        self.assertTrue(all(len(f) == 1 for f in reference.factors))
        expected_qgt, expected_energy = reference.evaluate(self.values)
        np.testing.assert_allclose(generalized_qgt, expected_qgt, atol=1e-10)
        self.assertAlmostEqual(energy, expected_energy)

    def test_term_expectations(self):
        bowtie = BowtieQGT(self.qc, self.hamiltonian)
        _, energy = bowtie.evaluate(self.values)
        state = Statevector(self.qc.assign_parameters(self.values))
        expected = [
            state.expectation_value(SparsePauliOp.from_sparse_list([(t, i, 1)], 6)).real
            for t, i, _ in self.hamiltonian.to_sparse_list()
        ]
        np.testing.assert_allclose(bowtie.last_term_expectations, expected, atol=1e-10)
        self.assertEqual(bowtie.last_term_expectations.dtype, float)
        self.assertAlmostEqual(
            energy, bowtie.energy_offset + bowtie.last_term_expectations @ bowtie.coeffs.real
        )

    def test_parameter_bowtie_spanning_two_factors(self):
        """A late gate between two factors' qubits: its tangent overlaps both factors at once."""
        qc = self.qc.copy()
        late = Parameter("late")
        qc.rzz(late, 1, 2)  # commutes with Z_0 and Z_3, so their cones stay {0, 1} and {2, 3}
        values = dict(zip(self.qc.parameters, self.values)) | {late: 0.9}
        hamiltonian = SparsePauliOp.from_sparse_list(
            [("ZZ", [0, 3], 1.0), ("XY", [0, 5], 0.5), ("Z", [1], 0.3)], num_qubits=6
        )
        bowtie = BowtieQGT(qc, hamiltonian)
        n = qc.num_parameters
        self.assertEqual([len(f) for f in bowtie.factors[n:]], [2, 2, 1])
        # some pair contracts one single-factor tangent with both factors of a split term
        self.assertTrue(
            any(
                {len(xs), len(ys)} == {1, 2} and all(labels for _, _, labels in xs + ys)
                for xs, ys in bowtie.split_slices.values()
            )
        )
        generalized_qgt, energy = bowtie.evaluate(values)

        def unsplit(qc, term, indices, cones=None):
            return [remove_idle_qubits(observable_bowtie(qc, term, indices))]

        with mock.patch.object(bowtieqgt, "term_bowties", unsplit):
            expected_qgt, _ = BowtieQGT(qc, hamiltonian).evaluate(values)
        np.testing.assert_allclose(generalized_qgt, expected_qgt, atol=1e-10)
        state = Statevector(qc.assign_parameters(values))
        self.assertAlmostEqual(energy, state.expectation_value(hamiltonian).real)
        variance = state.expectation_value((hamiltonian @ hamiltonian).simplify()).real - energy**2
        self.assertAlmostEqual(bowtie.extract_variance(generalized_qgt), variance)


class TestMPSBowties(unittest.TestCase):
    """Bowties wider than mps_threshold are simulated as MPS and contracted as networks."""

    def setUp(self):
        self.qc = QuantumCircuit(6)
        params = iter(ParameterVector("p", 30))
        for q in range(6):
            self.qc.ry(next(params), q)
            self.qc.rz(next(params), q)
        for q in range(3):  # long-range: cones {0,3}, {1,4}, {2,5} interleave in qubit order
            self.qc.rzz(next(params), q, q + 3)
        for q in range(6):
            self.qc.ry(next(params), q)
        self.qc.cx(0, 1)
        self.qc.rx(next(params), 1)
        self.values = np.random.default_rng(2).uniform(-np.pi, np.pi, self.qc.num_parameters)
        self.hamiltonian = SparsePauliOp.from_sparse_list(
            [
                ("ZZ", [2, 4], 1.0),  # factors {2,5} and {1,4}: interleaved
                ("XYZ", [0, 1, 2], 0.3),  # {0,1,3,4} and {2,5}
                ("ZZ", [0, 3], 0.5),  # one cone
                ("XY", [2, 5], -0.4),
                ("Y", [4], 0.2),
            ],
            num_qubits=6,
        )

    def test_exact_mps_matches_statevectors(self):
        expected_qgt, expected_energy = BowtieQGT(self.qc, self.hamiltonian).evaluate(self.values)
        for threshold in (0, 1, 2, 3):
            with self.subTest(threshold=threshold):
                bowtie = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=threshold, mps_cutoff=0)
                self.assertTrue(any(bowtie.is_mps) and bowtie._groups)
                generalized_qgt, energy = bowtie.evaluate(self.values)
                np.testing.assert_allclose(generalized_qgt, expected_qgt, atol=1e-10)
                self.assertAlmostEqual(energy, expected_energy)
                self.assertLess(bowtie.last_discarded_weight, 1e-12)

    def test_split_and_interleaved_factors_are_exercised(self):
        bowtie = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=2, mps_cutoff=0)
        n = self.qc.num_parameters
        self.assertEqual([len(f) for f in bowtie.factors[n:]], [2, 2, 1, 1, 1])
        kinds = {tuple(bowtie.is_mps[b] for b, _ in fs) for fs in bowtie.factors[n:]}
        self.assertIn((True, False), kinds)  # an MPS factor next to a statevector factor

    def test_truncated_mps_keeps_metric_psd(self):
        bowtie = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=0, max_bond=1)
        generalized_qgt, _ = bowtie.evaluate(self.values)
        self.assertGreater(bowtie.last_discarded_weight, 1e-3)
        self.assertGreater(np.linalg.eigvalsh(generalized_qgt.real).min(), -1e-10)
        self.assertGreater(np.linalg.eigvalsh(generalized_qgt).min(), -1e-10)

    def test_fused_gates_equal_the_circuit(self):
        rng = np.random.default_rng(0)

        def unitary(d):
            q, r = np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
            return q * (np.diag(r) / abs(np.diag(r)))

        def dense(gates, n):  # qubit 0 most significant, as in quimb
            u = np.eye(2**n, dtype=complex).reshape([2] * n + [2**n])
            for qubits, m in gates:
                k = len(qubits)
                op = m.reshape([2] * (2 * k))
                u = np.moveaxis(
                    np.tensordot(op, u, axes=(list(range(k, 2 * k)), qubits)), range(k), qubits
                )
            return u.reshape(2**n, 2**n)

        for _ in range(20):
            gates = []
            for _ in range(30):
                if rng.random() < 0.5:
                    gates.append(((int(rng.integers(4)),), unitary(2)))
                else:
                    gates.append(
                        (tuple(int(q) for q in rng.choice(4, 2, replace=False)), unitary(4))
                    )
            fused = fuse_gates(gates)
            self.assertLess(len(fused), len(gates))
            np.testing.assert_allclose(dense(fused, 4), dense(gates, 4), atol=1e-12)

    def test_worker_processes(self):
        serial = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=1, mps_cutoff=0)
        pooled = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=1, mps_cutoff=0, mps_workers=2)
        expected = serial.evaluate(self.values)[0]
        for _ in range(2):  # the second call reuses the pool
            np.testing.assert_allclose(pooled.evaluate(self.values)[0], expected, atol=1e-12)

    def test_gpu_overlaps(self):
        try:
            import cupy  # noqa: F401
        except ImportError:
            self.skipTest("CuPy is not installed")
        cpu = BowtieQGT(self.qc, self.hamiltonian, mps_threshold=2, mps_cutoff=0)
        gpu = BowtieQGT(
            self.qc, self.hamiltonian, mps_threshold=2, mps_cutoff=0, overlap_device="GPU"
        )
        np.testing.assert_allclose(gpu.evaluate(self.values)[0], cpu.evaluate(self.values)[0])

    def test_invalid_overlap_device(self):
        with self.assertRaises(ValueError):
            BowtieQGT(self.qc, self.hamiltonian, overlap_device="TPU")


if __name__ == "__main__":
    unittest.main()


class TestObservableBowtieOrdering(unittest.TestCase):
    """``bit_terms[k]`` acts on ``indices[k]``, as in ``SparsePauliOp.to_sparse_list``."""

    def test_mixed_pauli_light_cone(self):
        a, b = Parameter("a"), Parameter("b")
        qc = QuantumCircuit(2)
        qc.rz(a, 0)  # anticommutes with X on qubit 0
        qc.rx(b, 1)  # anticommutes with Z on qubit 1
        qc = qc.assign_parameters({a: 0.3, b: 0.7})
        bowtie = observable_bowtie(qc, "XZ", [0, 1])
        expected = qc.copy()
        expected.compose(PauliGate("ZX"), [0, 1], inplace=True)
        expected.compose(qc.inverse(), inplace=True)
        self.assertTrue(Operator(bowtie).equiv(Operator(expected)))

    def test_mixed_pauli_variance(self):
        """End to end: non-palindromic terms must give the exact energy and variance."""
        params = ParameterVector("p", 6)
        qc = QuantumCircuit(3)
        qc.h(range(3))
        for q in range(3):
            qc.rz(params[q], q)
            qc.rx(params[q + 3], q)
        qc.cx(0, 1)
        hamiltonian = SparsePauliOp.from_list([("IZX", 1.0), ("YZX", 0.7), ("XIY", -0.4)])
        values = [0.3, -0.8, 1.1, 0.5, 0.2, -0.6]
        bowtie = BowtieQGT(qc, hamiltonian)
        generalized_qgt, energy = bowtie.evaluate(values)
        expected_energy, expected_variance = _exact(qc, hamiltonian, values)
        self.assertAlmostEqual(energy, expected_energy)
        self.assertAlmostEqual(bowtie.extract_variance(generalized_qgt), expected_variance)
