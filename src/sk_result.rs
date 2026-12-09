use logosq::{circuits::Circuit, ndarray::Array2, num_complex::Complex64};
use crate::{labeled_gate::LabeledGate, utils::{distance, vec_to_circ, vec_to_gate}};


#[derive(Debug)]
pub struct SKResult {
    pub u : LabeledGate,
    pub gates : Vec<LabeledGate>,
    pub matrix: Array2<Complex64>,
    pub error: f64,
}

impl SKResult {
    /// Creates a new [`SKResult`].
    pub fn new(u: LabeledGate,gates: Vec<LabeledGate>) -> Self {
        let matrix : Array2<Complex64> = vec_to_gate(&gates).matrix().to_owned();
        let error : f64 = distance(u.matrix(), &matrix);
        SKResult { u, gates, matrix, error }
    }

    /// Returns a reference to the u of this [`SKResult`].
    pub fn u(&self) -> &LabeledGate {
        &self.u
    }

    /// Returns a reference to the gates of this [`SKResult`].
    pub fn gates(&self) -> &[LabeledGate] {
        &self.gates
    }

    /// Returns a reference to the matrix of this [`SKResult`].
    pub fn matrix(&self) -> &Array2<Complex64> {
        &self.matrix
    }

    /// Returns a reference to the circuit of this [`SKResult`].
    pub fn circuit(&self) -> Circuit {
        vec_to_circ(&self.gates)
    }

    /// Returns the error of this [`SKResult`].
    pub fn error(&self) -> f64 {
        self.error
    }

    /// Returns the labels of the gates this [`SKResult`].
    pub fn labels(&self) -> Vec<&str> {
        self.gates.iter().map(|x| x.label()).collect()
    }
}
