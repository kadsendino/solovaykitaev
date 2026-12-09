#[cfg(test)]
mod tests {
    use logosq::ndarray::Array2;
    use logosq::num_complex::Complex64;
    use solovaykitaev::basic_approx::BasicApproximation;
    use solovaykitaev::labeled_gate::{h_lgate, t_lgate};

    #[test]
    fn empty_sequence_is_identity() {
        let approx = BasicApproximation::new(vec![]);
        let identity: Array2<Complex64> = Array2::eye(2);

        assert!(approx.gates().is_empty());
        assert_eq!(approx.matrix(), &identity);
    }

    #[test]
    fn sequence_is_multiplied_from_left_to_right() {
        let approx = BasicApproximation::new(vec![h_lgate(), t_lgate()]);
        let h_t = h_lgate().matrix().dot(t_lgate().matrix());
        let t_h = t_lgate().matrix().dot(h_lgate().matrix());

        assert_eq!(approx.gates(), &[h_lgate(), t_lgate()]);
        assert_eq!(approx.matrix(), &h_t);
        assert_ne!(approx.matrix(), &t_h);
    }
}
