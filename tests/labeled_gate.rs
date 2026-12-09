mod common;

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use logosq::MatrixGate;
    use logosq::gates::matrix::{h_gate,t_gate,x_gate,z_gate,y_gate,s_gate};
    use solovaykitaev::{labeled_gate::*, utils::dagger};
    use logosq::num_complex::Complex64;
    use logosq::ndarray::Array2;

    use std::collections::HashSet;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use crate::common::{ERROR, approx_eq_complex_matrix};

    fn hash_of(g: &LabeledGate) -> u64 {
        let mut h = DefaultHasher::new();
        g.hash(&mut h);
        h.finish()
    }

    #[test]
    fn inverse_of_self_inverse_gate_keeps_label() {
        // H, X, Y, Z and I are self inverse, so no "^-1" is added.
        for g in [h_lgate(), x_lgate(), y_lgate(), z_lgate(), i_lgate()] {
            assert_eq!(g.inverse(), g);
        }
    }

    #[test]
    fn inverse_appends_suffix_and_daggers_matrix() {
        let t_inv = t_lgate().inverse();
        assert_eq!(t_inv.label(), "T^-1");
        assert_eq!(t_inv.matrix(), &dagger(t_lgate().matrix()));
    }

    #[test]
    fn inverse_of_inverse_restores_original_label() {
        let t_inv_inv = t_lgate().inverse().inverse();
        assert_eq!(t_inv_inv.label(), "T");
        assert!(approx_eq_complex_matrix(t_inv_inv.matrix(), t_lgate().matrix(), ERROR));
    }

    #[test]
    fn equal_label_and_matrix_are_equal() {
        assert_eq!(LabeledGate::new(h_gate(), "H"), LabeledGate::new(h_gate(), "H"));
    }

    #[test]
    fn different_labels_are_not_equal() {
        assert_ne!(LabeledGate::new(h_gate(), "H"), LabeledGate::new(h_gate(), "Hadamard"));
    }

    #[test]
    fn different_matrices_are_not_equal() {
        assert_ne!(LabeledGate::new(h_gate(), "G"), LabeledGate::new(x_gate(), "G"));
    }

    #[test]
    fn equality_is_bitwise_and_not_approximate() {
        // Documents a design decision: equality compares the floating-point bits,
        // a deviation of one rounding step already makes two gates different.
        let mut m = h_gate().matrix;
        m[[0, 0]].re = f64::from_bits(m[[0, 0]].re.to_bits() + 1);
        assert_ne!(LabeledGate::new(h_gate(), "H"), LabeledGate::new(MatrixGate::new(m), "H"));
    }

    #[test]
    fn equal_gates_have_equal_hashes() {
        // a == b  =>  hash(a) == hash(b)
        assert_eq!(hash_of(&h_lgate()), hash_of(&LabeledGate::new(h_gate(), "H")));
    }
}
