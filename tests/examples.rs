#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use logosq::gates::matrix::{h_gate, x_gate, z_gate, y_gate ,t_gate};
    use solovaykitaev::basis_gate_set::BasisGateSet;
    use solovaykitaev::labeled_gate::LabeledGate;
    use solovaykitaev::utils::{distance, optimize_circuit};
    use solovaykitaev::SolovayKitaev;

    #[test]
    fn example_zh_basis_approx_x() {
        let basis_gates : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(z_gate(), "Z")];
        let mut sk = SolovayKitaev::new(BasisGateSet::new(basis_gates),5);
        let result : Vec<LabeledGate> = sk.run(LabeledGate::new(x_gate(), "X"), 0);

        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["H","Z","H"]);
    }

    #[test]
    fn example_ht_basis_approx_z() {
        let basis_gates : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(t_gate(), "T")];
        let gate_to_approximate = LabeledGate::new(z_gate(), "Z");

        let mut sk = SolovayKitaev::new(BasisGateSet::new(basis_gates.clone()),4);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 0);
        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["T","T","T","T"]);

        let mut sk = SolovayKitaev::new(BasisGateSet::new(basis_gates.clone()),2);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 0);
        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["H"]);
    }

    #[test]
    fn example_ht_basis_approx_z_with_recursion() {
        let basis_gates : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(t_gate(), "T")];
        let gate_to_approximate = LabeledGate::new(z_gate(), "Z");

        let mut sk = SolovayKitaev::new(BasisGateSet::new(basis_gates.clone()),4);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 2);
        let binding = optimize_circuit(result);
        let gates_labels = binding.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["T","T","T","T"]);
    }
}
