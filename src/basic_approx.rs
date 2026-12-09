use logosq::{ndarray::Array2, num_complex::Complex64};

use crate::labeled_gate::LabeledGate;

#[derive(Debug)]
#[derive(Clone)]
pub struct BasicApproximation { 
    pub matrix: Array2<Complex64>, 
    pub gates: Vec<LabeledGate> 
}

impl BasicApproximation {
    /// Creates a new [`BasicApproximation`].
    pub fn new(gates: Vec<LabeledGate>) -> Self {
        let mut matrix : Array2<Complex64>;
        if gates.iter().len() == 0 {
            //create 0 Matrix so distance ||u-0|| = ||u||
            matrix = Array2::from_shape_vec((2, 2), vec![
                Complex64::new(1.0,  0.0), Complex64::new(0.0,  0.0),
                Complex64::new(0.0,  0.0), Complex64::new(1.0,  0.0),
                ]).unwrap();
        } else {
            matrix = gates.first().unwrap().matrix().clone();
            for gate in gates.iter().skip(1) {
                matrix = matrix.dot(gate.matrix());
            }
        }
        Self { matrix , gates }
    }

    /// Returns a reference to the matrix of this [`BasicApproximation`].
    pub fn matrix(&self) -> &Array2<Complex64> {
        &self.matrix
    }

    /// Returns a reference to the gates of this [`BasicApproximation`].
    pub fn gates(&self) -> &[LabeledGate] {
        &self.gates
    }
}


