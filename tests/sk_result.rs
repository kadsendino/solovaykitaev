#[cfg(test)]
mod tests {
    use logosq::State;
    use solovaykitaev::sk_result::SKResult;
    use solovaykitaev::labeled_gate::{h_lgate, t_lgate, z_lgate};

    #[test]
    fn labels_match_sequence() {
        let gates = vec![h_lgate(), t_lgate(), t_lgate().inverse(), h_lgate(), t_lgate()];
        let result = SKResult::new(z_lgate(), gates);

        assert_eq!(result.labels(), vec!["H", "T", "T^-1", "H", "T"]);
    }

    #[test]
    fn circuit_matches_sequence() {
        let gates = vec![h_lgate(), t_lgate(), t_lgate().inverse(), h_lgate(), t_lgate()];
        let result = SKResult::new(z_lgate(), gates);
        let circuit = result.circuit();

        assert_eq!(circuit.num_qubits(), 1);
        assert_eq!(circuit.num_operations(), 5);

        // simulating the circuit must give the same state as multiplying with the matrix
        let mut state = State::zero_state(1);
        circuit.execute_without_noise(&mut state).unwrap();
        let expected = result.matrix().dot(State::zero_state(1).vector());

        for (a, b) in state.vector().iter().zip(expected.iter()) {
            assert!((a - b).norm() < 1e-14);
        }
    }
}
