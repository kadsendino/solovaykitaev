#[cfg(test)]
mod tests {
    use solovaykitaev::basis_gate_set::BasisGateSet;
    use solovaykitaev::labeled_gate::{h_lgate, t_lgate};

    #[test]
    fn missing_inverses_are_added() {
        let basis = BasisGateSet::new(vec![h_lgate(), t_lgate()]);
        let labels: Vec<&str> = basis.basis_gates().iter().map(|g| g.label()).collect();

        // H is self-inverse and stays once, T^-1 is added at the end
        assert_eq!(labels, vec!["H", "T", "T^-1"]);
        assert_eq!(basis.basis_gates()[2], t_lgate().inverse());
    }
}
