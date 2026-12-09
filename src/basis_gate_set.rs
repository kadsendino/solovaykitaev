use crate::labeled_gate::LabeledGate;

#[derive(Debug)]
#[derive(Clone)]
pub struct BasisGateSet {
    pub basis_gates: Vec<LabeledGate>,
}

impl BasisGateSet {
    /// Creates a new [`BasisGateSet`].
    pub fn new(basis_gates: Vec<LabeledGate>) -> Self {

        // Extend BasisGateSet by missing inverses
        let mut extended_base = basis_gates.clone();
        for gate in &basis_gates {
            if !basis_gates.contains(&gate.inverse()) {
                extended_base.push(gate.inverse());
            }
        }

        Self { basis_gates: extended_base }
    }

    /// Returns a reference to the basis gates of this [`BasisGateSet`].
    pub fn basis_gates(&self) -> &[LabeledGate] {
        &self.basis_gates
    }

}
