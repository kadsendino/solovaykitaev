#![allow(dead_code)]
use logosq::{MatrixGate, State, ndarray::Array2, num_complex::Complex64};
use solovaykitaev::labeled_gate::LabeledGate;

pub const ERROR : f64 = 1e-14;

pub fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() < eps
}

pub fn approx_eq_complex(a: Complex64, b: Complex64, eps: f64) -> bool {
    (a.re - b.re).abs() < eps && (a.im - b.im).abs() < eps
}

pub fn approx_eq_complex_matrix(a: &Array2<Complex64>, b: &Array2<Complex64>, eps: f64) -> bool {
    approx_eq_complex(a[[0,0]], b[[0,0]], eps) && 
    approx_eq_complex(a[[0,1]], b[[0,1]], eps) && 
    approx_eq_complex(a[[1,0]], b[[1,0]], eps) && 
    approx_eq_complex(a[[1,1]], b[[1,1]], eps)
}

pub fn det(mat: &Array2<Complex64>) -> Complex64 {
    mat[[0,0]] * mat[[1,1]] - mat[[0,1]] * mat[[1,0]]
}

pub fn states_equal_up_to_phase(a: &State, b: &State, eps: f64) -> bool {
    let overlap: Complex64 = a
        .vector()
        .iter()
        .zip(b.vector().iter())
        .map(|(x, y)| x.conj() * y)
        .sum();
    (overlap.norm() - 1.0).abs() < eps
}

// returns Identity as LabeledGate for testing
pub fn i_gate() -> LabeledGate {
    let mat = Array2::eye(2).mapv(|x: f64| Complex64::new(x, 0.0));
    LabeledGate::new(MatrixGate::new(mat), "I")
}
