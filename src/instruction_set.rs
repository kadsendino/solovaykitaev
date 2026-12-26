use crate::labeled_gate::LabeledGate;

#[derive(Debug)]
#[derive(Clone)]
pub struct InstructionSet {
    pub basis_gates: Vec<LabeledGate>,
}

impl InstructionSet {
    /// Creates a new [`InstructionSet`].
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

    /// Returns a reference to the instructions of this [`InstructionSet`].
    pub fn instructions(&self) -> &[LabeledGate] {
        &self.basis_gates
    }

}
