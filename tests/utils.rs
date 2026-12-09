mod common;

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use logosq::{Gate, MatrixGate, State};
    use logosq::gates::matrix::{h_gate, x_gate, z_gate, y_gate ,t_gate};
    use logosq::ndarray::Array2;
    use logosq::num_complex::Complex64;
    use solovaykitaev::utils::{distance, eigenvalues, inverse_array, is_identity, optimize_circuit, spectralnorm, to_su2, vec_to_gate};
    use solovaykitaev::labeled_gate::LabeledGate;

    use crate::common::{ERROR, approx_eq, approx_eq_complex, approx_eq_complex_matrix, det, states_equal_up_to_phase};

    #[test]
    fn test_is_identity() {
        // H*H = I
        let i_matrix = h_gate().matrix.dot(&h_gate().matrix);
        assert!(is_identity(&i_matrix,ERROR));

        let i_matrix = z_gate().matrix.dot(&z_gate().matrix);
        assert!(is_identity(&i_matrix,ERROR));

        // H ≠ I 
        assert!(!is_identity(&h_gate().matrix, ERROR));
        assert!(!is_identity(&x_gate().matrix, ERROR));
        assert!(!is_identity(&y_gate().matrix, ERROR));
        assert!(!is_identity(&z_gate().matrix, ERROR));
        assert!(!is_identity(&t_gate().matrix, ERROR));
    }


    #[test]
    fn test_eigenvalues() {
        // wolframalpha.com
        // I has eigenvalues 1 ,  1
        assert_eq!(eigenvalues(&Array2::eye(2)),vec![1.0,1.0]);
        // H has eigenvalues 1 , -1
        // Due to floating point impresicion use approx_eq
        assert!(approx_eq(eigenvalues(&h_gate().matrix)[0], 1.0,ERROR));
        assert!(approx_eq(eigenvalues(&h_gate().matrix)[1],-1.0,ERROR));
        // Z has eigenvalues 1 , -1
        assert_eq!(eigenvalues(&x_gate().matrix),vec![1.0,-1.0]);
        // X has eigenvalues 1 , -1
        assert_eq!(eigenvalues(&z_gate().matrix),vec![1.0,-1.0]);

        // A =  [[4, 1], [2, 3]] => eigenvalues [5, 2]
        let a = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex64::new(4.0, 0.0), Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0),
            ],
        ).unwrap();
        assert_eq!(eigenvalues(&a),vec![5.0,2.0]);

        // B = [[4, 1+i*sqrt2], [1-i*sqrt2, 2]] => eigenvalues [5, 1]
        let b = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex64::new(2.0, 0.0), Complex64::new(1.0, 2.0_f64.sqrt()),
                Complex64::new(1.0, -2.0_f64.sqrt()), Complex64::new(4.0, 0.0),
            ],
        ).unwrap();
        assert_eq!(eigenvalues(&b),vec![5.0,1.0]);

    }

    #[test]
    fn test_spectralnorm() {
        // Hermitian => spectral norm = max eigenvalue
        assert!(approx_eq(spectralnorm(&h_gate().matrix), 1.0,ERROR));
        assert!(approx_eq(spectralnorm(&x_gate().matrix), 1.0,ERROR));
        assert!(approx_eq(spectralnorm(&z_gate().matrix), 1.0,ERROR));
        assert!(approx_eq(spectralnorm(&Array2::eye(2) ), 1.0,ERROR));

        // B = [[4, 1+i*sqrt2], [1-i*sqrt2, 2]], eigenvalues [5, 1]
        // Hermitian => spectral norm = max eigenvalue
        let b = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex64::new(2.0, 0.0), Complex64::new(1.0, 2.0_f64.sqrt()),
                Complex64::new(1.0, -2.0_f64.sqrt()), Complex64::new(4.0, 0.0),
            ],
        ).unwrap();
        assert_eq!(spectralnorm(&b), 5.0);
    }

    #[test]
    fn test_inverse_array() {
        let gates = vec![LabeledGate::new(h_gate(), "H"), LabeledGate::new(x_gate(), "X")];
        let inv = inverse_array(&gates);
        assert_eq!(inv.len(), gates.len());
        assert_eq!(inv.iter().map(|u| u.label()).collect::<Vec<_>>(),vec!["X","H"]);
        let product = gates[0].matrix().dot(gates[1].matrix());
        let product_inv = inv[0].matrix().dot(inv[1].matrix());
        assert!(approx_eq_complex_matrix(&product.dot(&product_inv),&Array2::eye(2) , ERROR));

        // empty array returns empty array
        assert_eq!(inverse_array(&[]), &[]);
    }

    #[test]
    fn test_vec_to_gate() {
        // empty array returns identity
        assert_eq!(vec_to_gate(&[]), LabeledGate::new(MatrixGate { matrix:Array2::eye(2) },"I"));

        let gates = vec![LabeledGate::new(z_gate(), "Z"), LabeledGate::new(z_gate(), "Z")];
        assert_eq!(vec_to_gate(&gates).label(),"ZZ");
        assert_eq!(vec_to_gate(&gates).matrix(),Array2::eye(2));
    }

    #[test]
    fn test_to_su2() {
        let gates = vec![h_gate(),x_gate(),y_gate(),z_gate(),t_gate()];
        for gate in gates {
            let g = MatrixGate { matrix: to_su2(&gate.matrix) };
            assert!(approx_eq_complex(det(&g.matrix),Complex64::new(1.0, 0.0),ERROR));
            let states = vec![State::zero_state(1),State::one_state(1),State::plus_state(1)];
            for state in states {
                let mut s1 = state.clone();
                let mut s2 = state.clone();
                gate.apply(&mut s1);
                g.apply(&mut s2);
                s1.normalize();
                s2.normalize();
                assert!(states_equal_up_to_phase(&s1, &s2, ERROR));
            }
        }
    }
}
