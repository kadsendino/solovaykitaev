use std::hash::Hasher;
use std::hash::Hash;

use logosq::gates::matrix::{h_gate,t_gate,x_gate,z_gate,y_gate,s_gate};
use logosq::{Gate, MatrixGate, ndarray::Array2};
use logosq::num_complex::Complex64;

use crate::utils::dagger;
use crate::utils::is_identity;

#[derive(Debug)]
#[derive(Clone)]
pub struct LabeledGate {
    pub gate: MatrixGate,
    pub label : String
}

impl LabeledGate {
    /// Creates a new [`LabeledGate`].
    pub fn new(gate: MatrixGate, label: &str) -> Self {
        Self { gate, label: label.to_string() }
    }

    /// Returns a reference to the label of this [`LabeledGate`].
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns a reference to the gate of this [`LabeledGate`].
    pub fn gate(&self) -> &MatrixGate {
        &self.gate
    }

    /// Returns a reference to the matrix of this [`LabeledGate`].
    pub fn matrix(&self) -> &Array2<Complex64> {
        self.gate.matrix()
    }

    /// Returns the inverse of this [`LabeledGate`].
    pub fn inverse(&self) -> LabeledGate {
        if is_identity(&self.gate.matrix.dot(&self.gate.matrix), 1e-14) {
            self.to_owned()
        } else if let Some(base) = self.label.strip_suffix("^-1") {
            LabeledGate { gate: MatrixGate { matrix: dagger(&self.gate.matrix) }, label: base.to_string() }
        } else {
            LabeledGate { gate: MatrixGate { matrix: dagger(&self.gate.matrix) }, label: format!("{}^-1", self.label) }
        }
    }
}

/// implementation of Gate trait from logosq to use Logosq Circuit
impl Gate for LabeledGate {
    fn apply(&self, state: &mut logosq::State) {
        self.gate.apply(state);
    }
}

/// implementation for Hash Trait for LabeledGate to use a HashMap
impl Hash for LabeledGate {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.label.hash(state);
    }
}

/// implementation for PartialEq Trait for LabeledGate
impl PartialEq for LabeledGate {
    fn eq(&self, other: &Self) -> bool {
        if self.label != other.label {
            return false;
        }
        let a = self.gate.matrix();
        let b = other.gate.matrix();
        a.shape() == b.shape()
            && a.iter().zip(b.iter()).all(|(x, y)| {
                x.re.to_bits() == y.re.to_bits()
                    && x.im.to_bits() == y.im.to_bits()
            })
    }
}

/// implementation for Eq Trait for LabeledGate
impl Eq for LabeledGate {}

// reexporting MatrixGate as LabeledGate
pub fn h_lgate() -> LabeledGate {
    LabeledGate::new(h_gate(), "H")
}

pub fn x_lgate() -> LabeledGate {
    LabeledGate::new(x_gate(), "X")
}

pub fn y_lgate() -> LabeledGate {
    LabeledGate::new(y_gate(), "Y")
}

pub fn z_lgate() -> LabeledGate {
    LabeledGate::new(z_gate(), "Z")
}

pub fn t_lgate() -> LabeledGate {
    LabeledGate::new(t_gate(), "T")
}

pub fn s_lgate() -> LabeledGate {
    LabeledGate::new(s_gate(), "S")
}

pub fn i_lgate() -> LabeledGate {
    let mat = Array2::eye(2).mapv(|x: f64| Complex64::new(x, 0.0));
    LabeledGate::new(MatrixGate::new(mat), "I")
}
