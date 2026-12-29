mod common;

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    #![allow(dead_code)]
    use std::error;

    use logosq::vis::gate;
    use logosq::{Gate, MatrixGate, State};
    use logosq::gates::matrix::{h_gate, x_gate, z_gate, y_gate ,t_gate};
    use logosq::ndarray::Array2;
    use logosq::num_complex::Complex64;
    use solovaykitaev::utils::{dagger, distance, eigenvalues, inverse_array, is_identity, optimize_circuit, spectralnorm, su2_from_axis_angle, to_su2, vec_to_gate};
    use solovaykitaev::labeled_gate::{LabeledGate, h_lgate, t_lgate, x_lgate, y_lgate, z_lgate};
    use solovaykitaev::instruction_set::InstructionSet;
    use solovaykitaev::SolovayKitaev;

    use crate::common::{ERROR, approx_eq,i_gate};

    #[test]
    fn test_calculate_basic_approximation() {
        let h : LabeledGate = LabeledGate::new(h_gate(), "H");
        let t : LabeledGate = LabeledGate::new(t_gate(), "T");
        let z : LabeledGate = LabeledGate::new(z_gate(), "z");

        let instructions_set = InstructionSet::new(vec![h.clone()]);
        let sk = SolovayKitaev::new(instructions_set, 6);
        let basic_approx: Vec<LabeledGate> = sk.calculate_basic_approximation(h.clone());
        let basic_approx_labels = basic_approx.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(basic_approx_labels,vec!["H"]);

        let instructions_set = InstructionSet::new(vec![h.clone(),t.clone()]);
        let sk = SolovayKitaev::new(instructions_set, 6);
        let basic_approx: Vec<LabeledGate> = sk.calculate_basic_approximation(z);
        let basic_approx_labels = basic_approx.iter().map(|x| x.label()).collect::<Vec<_>>();
        assert_eq!(basic_approx_labels,vec!["T","T","T","T"])
    }

    #[test]
    fn test_sk_does_not_panic_and_produces_a_circuit() {
        let instructions_set = InstructionSet::new(vec![
            LabeledGate::new(h_gate(), "H"),
            LabeledGate::new(t_gate(), "T"),
        ]);
        let mut sk = SolovayKitaev::new(instructions_set, 2);
        let _circ = sk.sk(i_gate(), 0);
    }

    // generic function to test multiple inputs
    fn test_run_error_decreases_with_depth(sk : &mut SolovayKitaev,target : LabeledGate,max_depth : u64) {
        let mut errors = vec![];

        for depth in 0..=max_depth {
            let result = sk.run(target.clone(), depth);
            let product = vec_to_gate(&result);
            let err = distance(product.matrix(), target.matrix());
            println!("depth {depth}: error = {err}");
            errors.push(err);
        }

        for i in 1..errors.len() {
            assert!(
                errors[i] <= errors[i - 1] + ERROR,
                "error increased going from depth {} ({}) to depth {} ({})",
                i - 1, errors[i - 1], i, errors[i]
            );
        }

        assert!(
            errors[max_depth as usize] < errors[0] + ERROR,
            "error at depth {} ({}) should be smaller than depth 0 ({})",
            max_depth, errors[max_depth as usize], errors[0]
        );

    }

    #[test]
    fn test_run_error_decreases_with_depth_instances() {
        let instructions_set = InstructionSet::new(vec![
            LabeledGate::new(h_gate(), "H"),
            LabeledGate::new(t_gate(), "T"),
        ]);
        let mut sk = SolovayKitaev::new(instructions_set, 2);
        let max_depth = 3;

        let target = LabeledGate::new(y_gate(), "Y");
        test_run_error_decreases_with_depth(&mut sk, target, max_depth);
        let target = LabeledGate::new(z_gate(), "Z");
        test_run_error_decreases_with_depth(&mut sk, target, max_depth);
    }

    #[test]
    fn test_gc_decompose() {
        let instructions_set = InstructionSet::new(vec![
            LabeledGate::new(h_gate(), "H"),
            LabeledGate::new(t_gate(), "T"),
        ]);
        let sk = SolovayKitaev::new(instructions_set, 2);

        let test_gates = vec![h_lgate(),x_lgate(),y_lgate(),z_lgate(),t_lgate()];

        for gate in test_gates {
            let (v,w) : (LabeledGate,LabeledGate) = sk.gc_decompose(&gate);

            // Check if || V·W·V†·W† - Gate || = 0.0
            let v_dot_w = v.matrix().dot(w.matrix());
            let vd_dot_wd = dagger(v.matrix()).dot(&dagger(w.matrix()));
            let all = v_dot_w.dot(&vd_dot_wd);

            println!("Running Gate: {}",gate.label());
            println!("||I-V|| = {}", distance(i_gate().matrix(), v.matrix()));
            println!("||I-W|| = {}", distance(i_gate().matrix(), w.matrix()));
            assert!(approx_eq(distance(i_gate().matrix(), v.matrix()),distance(i_gate().matrix(), w.matrix()),1e-8));

            println!("√||I-Gate||/2  = {}", (distance(i_gate().matrix(), gate.matrix())/2.0).sqrt() );
            assert!(approx_eq(distance(i_gate().matrix(), v.matrix()),(distance(i_gate().matrix(), gate.matrix())/2.0).sqrt(),0.2));

            println!("||V·W·V†·W† - Gate|| = {}  (should be ~0)", distance(&all, gate.matrix()));
            assert!(approx_eq(distance(&all, &to_su2(gate.matrix())), 0.0, ERROR));
        }
    }

    #[test]
    fn test_gc_decompose2() {
        let instructions_set = InstructionSet::new(vec![
            LabeledGate::new(h_gate(), "H"),
            LabeledGate::new(t_gate(), "T"),
        ]);
        let sk = SolovayKitaev::new(instructions_set, 2);

        // Gate with p̂ = -n̂: the inverse of the commutator Rx(phi)·Ry(phi)·Rx(phi)†·Ry(phi)†
        let phi = 0.7;
        let rx = su2_from_axis_angle(&[1.0, 0.0, 0.0], phi);
        let ry = su2_from_axis_angle(&[0.0, 1.0, 0.0], phi);
        let comm = rx.dot(&ry).dot(&dagger(&rx)).dot(&dagger(&ry));
        let gate = LabeledGate::new(MatrixGate { matrix: dagger(&comm) }, "p = -n");

        let (v,w) : (LabeledGate,LabeledGate) = sk.gc_decompose(&gate);

        // Check if || V·W·V†·W† - Gate || = 0.0
        let v_dot_w = v.matrix().dot(w.matrix());
        let vd_dot_wd = dagger(v.matrix()).dot(&dagger(w.matrix()));
        let all = v_dot_w.dot(&vd_dot_wd);

        println!("Running Gate: {}",gate.label());
        println!("||I-V|| = {}", distance(i_gate().matrix(), v.matrix()));
        println!("||I-W|| = {}", distance(i_gate().matrix(), w.matrix()));
        assert!(approx_eq(distance(i_gate().matrix(), v.matrix()),distance(i_gate().matrix(), w.matrix()),1e-8));

        println!("√||I-Gate||/2  = {}", (distance(i_gate().matrix(), gate.matrix())/2.0).sqrt() );
        assert!(approx_eq(distance(i_gate().matrix(), v.matrix()),(distance(i_gate().matrix(), gate.matrix())/2.0).sqrt(),0.2));

        println!("||V·W·V†·W† - Gate|| = {}  (should be ~0)", distance(&all, &to_su2(gate.matrix())));
        assert!(approx_eq(distance(&all, &to_su2(gate.matrix())), 0.0, ERROR));
    }
}
