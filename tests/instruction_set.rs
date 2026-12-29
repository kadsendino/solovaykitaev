#[cfg(test)]
mod tests {
    use solovaykitaev::instruction_set::InstructionSet;
    use solovaykitaev::labeled_gate::{h_lgate, t_lgate};

    #[test]
    fn missing_inverses_are_added() {
        let instructions_set = InstructionSet::new(vec![h_lgate(), t_lgate()]);
        let labels: Vec<&str> = instructions_set.instructions().iter().map(|g| g.label()).collect();

        // H is self-inverse and stays once, T^-1 is added at the end
        assert_eq!(labels, vec!["H", "T", "T^-1"]);
        assert_eq!(instructions_set.instructions()[2], t_lgate().inverse());
    }
}
