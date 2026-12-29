#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use logosq::gates::matrix::{h_gate, x_gate, z_gate, y_gate ,t_gate};
    use solovaykitaev::instruction_set::{self, InstructionSet};
    use solovaykitaev::labeled_gate::LabeledGate;
    use solovaykitaev::utils::{distance, optimize_circuit, to_su2};
    use solovaykitaev::SolovayKitaev;

    use logosq::gates::{MatrixGate, matrix};
    use logosq::ndarray::Array2;
    use logosq::num_complex::Complex64;
    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    #[test]
    fn thesis_example() {
        let zero = Complex64::new(0.0, 0.0);

        // H' = iH = i/sqrt(2) * [[1, 1], [1, -1]]
        let ih_matrix = Array2::from_shape_vec((2, 2), vec![
            Complex64::new(0.0,  FRAC_1_SQRT_2), Complex64::new(0.0,  FRAC_1_SQRT_2),
            Complex64::new(0.0,  FRAC_1_SQRT_2), Complex64::new(0.0, -FRAC_1_SQRT_2),
        ]).unwrap();
        let ih = LabeledGate::new(MatrixGate { matrix: ih_matrix }, "iH");
        println!("target iH={:?}", ih.matrix());

        // T' = diag(e^{-i pi/8}, e^{i pi/8})
        let (c, s) = ((PI / 8.0).cos(), (PI / 8.0).sin());
        let t_matrix = Array2::from_shape_vec((2, 2), vec![
            Complex64::new(c, -s), zero,
            zero,                  Complex64::new(c, s),
        ]).unwrap();
        let t = LabeledGate::new(MatrixGate { matrix: t_matrix.clone() }, "T'");
        println!("target T'={:?}", t_matrix);

        // (T')^† = diag(e^{i pi/8}, e^{-i pi/8}), needed for target U
        let t_dg_matrix = Array2::from_shape_vec((2, 2), vec![
            Complex64::new(c, s), zero,
            zero,                 Complex64::new(c, -s),
        ]).unwrap();
        let t_dg = LabeledGate::new(MatrixGate { matrix: t_dg_matrix.clone() }, "T'^-1");
        println!("target T^-1'={:?}", t_dg_matrix.clone());

        let instruction_set: Vec<LabeledGate> = vec![ih.clone(), t.clone()];

        // construct the target as 5-gate sequence
        // U = iH * T' * iH * (T')^† * iH
        let word: Vec<&LabeledGate> = vec![&ih, &t, &ih, &t_dg, &ih];
        let mut matrix = word[0].matrix().clone();
        for g in &word[1..] {
            matrix = matrix.dot(g.matrix());
        }
        let matrix = to_su2(&matrix); // re-normalize after the product, just in case

        println!("target U = iH·T'·iH·T'^-1·iH =\n{:?}", matrix);
        let gate_to_approximate = LabeledGate::new(MatrixGate { matrix: matrix.clone() }, "U");

        let mut sk: SolovayKitaev = SolovayKitaev::new(InstructionSet::new(instruction_set),1);
        let result = sk.sk_target(gate_to_approximate.clone(), 0.001);

        assert_eq!(result.labels(),vec!["iH","T'","iH^-1","T'^-1","iH","T'^-1","iH^-1","T'","T'^-1","iH^-1","T'"])
    }

    #[test]
    fn example_zh_instructions_set_approx_x() {
        let instructions : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(z_gate(), "Z")];
        let mut sk = SolovayKitaev::new(InstructionSet::new(instructions),5);
        let result : Vec<LabeledGate> = sk.run(LabeledGate::new(x_gate(), "X"), 0);

        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["H","Z","H"]);
    }

    #[test]
    fn example_ht_instructions_set_approx_z() {
        let instructions : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(t_gate(), "T")];
        let gate_to_approximate = LabeledGate::new(z_gate(), "Z");

        let mut sk = SolovayKitaev::new(InstructionSet::new(instructions.clone()),4);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 0);
        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["T","T","T","T"]);

        let mut sk = SolovayKitaev::new(InstructionSet::new(instructions.clone()),2);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 0);
        let gates_labels = result.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["H"]);
    }

    #[test]
    fn example_ht_instructions_set_approx_z_with_recursion() {
        let instructions : Vec<LabeledGate> = vec![LabeledGate::new(h_gate(), "H"),LabeledGate::new(t_gate(), "T")];
        let gate_to_approximate = LabeledGate::new(z_gate(), "Z");

        let mut sk = SolovayKitaev::new(InstructionSet::new(instructions.clone()),4);
        let result : Vec<LabeledGate> = sk.run(gate_to_approximate.clone(), 2);
        let binding = optimize_circuit(result);
        let gates_labels = binding.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(gates_labels,vec!["T","T","T","T"]);
    }
}
