use crate::labeled_gate::LabeledGate;

#[derive(Debug)]
#[derive(Clone)]
pub struct InstructionSet {
    pub instructions: Vec<LabeledGate>,
}

impl InstructionSet {
    /// Creates a new [`InstructionSet`].
    pub fn new(instructions: Vec<LabeledGate>) -> Self {

        // Extend InstructionSet by missing inverses
        let mut extended_base = instructions.clone();
        for gate in &instructions {
            if !instructions.contains(&gate.inverse()) {
                extended_base.push(gate.inverse());
            }
        }

        Self { instructions: extended_base }
    }

    /// Returns a reference to the instructions of this [`InstructionSet`].
    pub fn instructions(&self) -> &[LabeledGate] {
        &self.instructions
    }

}
