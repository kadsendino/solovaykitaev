use core::f64;
use logosq::num_complex::ComplexFloat;
use logosq::{MatrixGate, ndarray::Array2, num_complex::Complex64, prelude::Circuit};
use crate::labeled_gate::LabeledGate;

/// For the distance the Operator Norm is used: `d(U,V) = || U - V ||`.
/// Because the Solovay-Kitaev algorithm does not give a presice Operator Norm, we use the spectralnorm.
pub fn distance(u : &Array2<Complex64> ,v : &Array2<Complex64>) -> f64 {
    spectralnorm(&(u-v))
}

/// spectral norm implemented Roger A. Horn and Charles R. Johnson. Norms for vectors and matrices. Cambridge University Press, 1985, pp. 257–342.
pub fn spectralnorm(u: &Array2<Complex64>) -> f64 {
    let eigvals = eigenvalues(&dagger(u).dot(u));
    let lambda_max: f64 = if eigvals[0] > eigvals[1] {
        eigvals[0]
    } else {
        eigvals[1]
    };
    lambda_max.sqrt()
}

/// Computes the eigenvalues of a 2x2 matrix
pub fn eigenvalues(u: &Array2<Complex64>) -> Vec<f64> {
    // For a 2x2 matrix, eigenvalues satisfy: λ² - tr(U)λ + det(U) = 0
    let trace = u[[0, 0]] + u[[1, 1]];
    let det = u[[0, 0]] * u[[1, 1]] - u[[0, 1]] * u[[1, 0]];

    let m = trace / Complex64::new(2.0, 0.0);
    let discriminant = m * m - det;

    let discriminant_real = discriminant.re.max(0.0);
    let sqrt_disc = discriminant_real.sqrt();
 
    let lambda1 = m.re + sqrt_disc;
    let lambda2 = m.re - sqrt_disc;

    vec![lambda1, lambda2]
}

/// transpoeses and conjugates all matrices in vec
/// reverse array because (AB)⁻¹ = B⁻¹ A⁻¹
pub fn inverse_array(c: &[LabeledGate]) -> Vec<LabeledGate> {
    let mut x: Vec<LabeledGate> = c.iter().map(|u| u.inverse()).collect::<Vec<LabeledGate>>();
    x.reverse();
    x
}

/// transpoeses and conjugates matrix
pub fn dagger(u: &Array2<Complex64>) -> Array2<Complex64> {
    u.t().mapv(|x| x.conj())
}

/// creates a logosq circuit out of a series of gates
pub fn vec_to_circ(labeled_gate_vector : &[LabeledGate]) -> Circuit {
    let mut circ : Circuit = Circuit::new(1);
    labeled_gate_vector.iter().for_each(|gate: &LabeledGate| {
        let _ = circ.add_matrix_gate(gate.matrix().clone(), vec![0], gate.label());
    });
    circ
}

/// transforms a series of gates to a single one.
pub fn vec_to_gate(labeled_gate_vector : &[LabeledGate]) -> LabeledGate {
    let mat : Array2<Complex64> = labeled_gate_vector.iter().fold(
            Array2::eye(2),
            |acc, gate| acc.dot(gate.matrix())
    );

    let label: String = if labeled_gate_vector.is_empty() {
        "I".to_string()
    } else {
        labeled_gate_vector
            .iter()
            .map(|gate| gate.label())
            .collect::<Vec<_>>()
            .join("")
    };
    LabeledGate::new(MatrixGate { matrix: mat},&label)
}

/// checks if given matrix is identity 
pub fn is_identity(matrix: &Array2<Complex64>, epsilon: f64) -> bool {
    let (rows, cols) = matrix.dim();
    if rows != cols {
        return false;
    }
    for ((i, j), val) in matrix.indexed_iter() {
        let expected = if i == j { Complex64::new(1.0, 0.0) } else { Complex64::new(0.0, 0.0) };
        let diff : Complex64 = val - expected;

        if diff.re.abs() > epsilon || diff.im.abs() > epsilon {
            return false;
        }
    }
    true
}

/// Extract the Bloch-sphere rotation axis from an SU(2) matrix,
/// given the already-computed sin(θ/2).
///   Rn(θ) = cos(θ/2)I - i*sin(θ/2)*(n_x*X + n_y*Y + n_z*Z) , which implies:
///   n_x = −Im(U[0,1]) / sin(θ/2)
///   n_y = −Re(U[0,1]) / sin(θ/2)
///   n_z = −Im(U[0,0]) / sin(θ/2)
/// in Nielsen & Chuang (2000), eq. (4.8), p.174,
pub fn axis(mat: &Array2<Complex64>) -> [f64; 3] {
    // trace formula (see lib.rs -> gc-decompose)
    let cos_half_theta = ((mat[[0,0]].re + mat[[1,1]].re) / 2.0).clamp(-1.0, 1.0);
    // sin(θ/2) = sqrt( 1 -  cos(θ/2)² )
    let sin_half_theta = (1.0 - cos_half_theta * cos_half_theta).sqrt();
    let d = if sin_half_theta.abs() < 1e-12 { 1.0 } else { sin_half_theta };
    [
        -mat[[0, 1]].im / d,
        -mat[[0, 1]].re / d,
        -mat[[0, 0]].im / d,
    ]
}

/// Build the SU(2) rotation matrix Rn̂(θ) from axis and angle.
/// For more see axis function
pub fn su2_from_axis_angle(axis: &[f64; 3], angle: f64) -> Array2<Complex64> {
    let c = (angle / 2.0).cos();
    let s = (angle / 2.0).sin();
    let (nx, ny, nz) = (axis[0], axis[1], axis[2]);
    let norm = (nx*nx + ny*ny + nz*nz).sqrt();
    let (nx, ny, nz) = (nx/norm, ny/norm, nz/norm);
    Array2::from_shape_vec(
        (2, 2),
        vec![
            Complex64::new(c,        -nz * s),
            Complex64::new(-ny * s,  -nx * s),
            Complex64::new( ny * s,  -nx * s),
            Complex64::new(c,         nz * s),
        ],
    ).unwrap()
}

/// removes reduntant gates by filtering sequences of gates that are equal to identity
pub fn optimize_circuit(gates: Vec<LabeledGate>) -> Vec<LabeledGate> {
    let mut changed = true;
    let mut current = gates;

    while changed {
        changed = false;
        let mut optimized: Vec<LabeledGate> = Vec::new();
        let mut i = 0;

        while i < current.len() {
            // try to find a window starting at i that multiplies to identity
            let mut found = false;
            for window in 2..=current.len() - i {
                // multiply all gates in window together
                let mut product = Array2::eye(2).mapv(|x: f64| Complex64::new(x, 0.0));
                (i..i+window).for_each(|j| {
                    product = product.dot(current[j].matrix());
                });
                if is_identity(&product, 1e-10) {
                    // skip all gates in this window
                    i += window;
                    found = true;
                    changed = true;
                    break;
                }
            }
            if !found {
                optimized.push(current[i].clone());
                i += 1;
            }
        }
        current = optimized;
    }
    current
}

/// phase shift to transform U(2) -> SU(2)
pub fn to_su2(mat: &Array2<Complex64>) -> Array2<Complex64> {
    let det = mat[[0,0]] * mat[[1,1]] - mat[[0,1]] * mat[[1,0]];
    let phase = -det.arg() / 2.0;
    mat.mapv(|x| x * Complex64::new(phase.cos(), phase.sin()))
}

pub fn print_labels(a: &[LabeledGate]) {
    println!("{:?}",a.iter().map(|gate| gate.label()).collect::<Vec<_>>());
}

pub fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    ]
}

pub fn norm3(a: &[f64; 3]) -> f64 {
    (a[0]*a[0] + a[1]*a[1] + a[2]*a[2]).sqrt()
}
