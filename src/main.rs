#![allow(unused_imports)]
// use logosq::circuits::Circuit;
use logosq::gates::{MatrixGate, matrix};
use logosq::gates::matrix::{h_gate,t_gate,x_gate,z_gate,y_gate,s_gate};

use logosq::prelude::Circuit;
use logosq::vis::gate;
use solovaykitaev::SolovayKitaev;
use solovaykitaev::labeled_gate::{LabeledGate, z_lgate};
use solovaykitaev::basis_gate_set::BasisGateSet;
use solovaykitaev::sk_result::SKResult;
use solovaykitaev::utils::{distance, optimize_circuit, su2_from_axis_angle, to_su2, vec_to_gate};
use logosq::ndarray::Array2;
use logosq::num_complex::Complex64;

use solovaykitaev::labeled_gate::{h_lgate,t_lgate,y_lgate};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

fn main() {
    let zero = Complex64::new(0.0, 0.0);

    // H' = iH = i/sqrt(2) * [[1, 1], [1, -1]]
    let ih_matrix = Array2::from_shape_vec((2, 2), vec![
        Complex64::new(0.0,  FRAC_1_SQRT_2), Complex64::new(0.0,  FRAC_1_SQRT_2),
        Complex64::new(0.0,  FRAC_1_SQRT_2), Complex64::new(0.0, -FRAC_1_SQRT_2),
    ]).unwrap();
    let ih = LabeledGate::new(MatrixGate { matrix: ih_matrix }, "iH");
    println!("target iH={:?}", ih.matrix());

    // T' = diag(e^{-i pi/8}, e^{i pi/8})
    let (c, s) = ((PI / 8.0).cos(), (PI / 8.0).sin());
    let t_matrix = Array2::from_shape_vec((2, 2), vec![
        Complex64::new(c, -s), zero,
        zero,                  Complex64::new(c, s),
    ]).unwrap();
    let t = LabeledGate::new(MatrixGate { matrix: t_matrix.clone() }, "T");
    println!("target T'={:?}", t_matrix);

    // (T')^† = diag(e^{i pi/8}, e^{-i pi/8}), needed for target U
    let t_dg_matrix = Array2::from_shape_vec((2, 2), vec![
        Complex64::new(c, s), zero,
        zero,                 Complex64::new(c, -s),
    ]).unwrap();
    let t_dg = LabeledGate::new(MatrixGate { matrix: t_dg_matrix.clone() }, "Tdg");
    println!("target Tdg'={:?}", t_dg_matrix.clone());

    let basis_gates: Vec<LabeledGate> = vec![ih.clone(), t.clone()];

    // construct the target as 5-gate sequence
    // U = iH * T' * iH * (T')^† * iH
    let word: Vec<&LabeledGate> = vec![&ih, &t, &ih, &t_dg, &ih];
    let mut matrix = word[0].matrix().clone();
    for g in &word[1..] {
        matrix = matrix.dot(g.matrix());
    }
    let matrix = to_su2(&matrix); // re-normalize after the product, just in case

    println!("target U = iH·T·iH·Tdg·iH =\n{:?}", matrix);
    let gate_to_approximate = LabeledGate::new(MatrixGate { matrix: matrix.clone() }, "U");

    // let basis_gates : Vec<LabeledGate> = vec![h_lgate(),t_lgate()];

    let matrix = Array2::from_shape_vec((2, 2), vec![
                Complex64::new(0.0,  0.5), Complex64::new(-0.5,  0.7),
                Complex64::new(0.5,  0.7), Complex64::new(0.0,  -0.5),
                ]).unwrap();
    let gate_to_approximate = LabeledGate::new(MatrixGate { matrix },"U");

    // let gate_to_approximate = y_lgate();

    // println!("{:?}",matrix);
    // let gate_to_approximate = LabeledGate::new(MatrixGate { matrix }, "U");

    let mut sk: SolovayKitaev = SolovayKitaev::new(BasisGateSet::new(basis_gates),3);
    let result = sk.sk_target(gate_to_approximate.clone(), 0.001);
    // let result : SKResult = sk.sk(gate_to_approximate.clone(),1);
    let app = sk.basic_approximations();
    for approx in app {
        println!("{:.4}: {:?}", distance(approx.matrix(),gate_to_approximate.matrix()) , approx.gates().iter().map(|f| f.label()).collect::<Vec<_>>());
    }
    //
    // let result = optimize_circuit(result);
    println!("---------------------------------------------------------------------------");
    println!("{:.4}: {:?}", result.error , result.labels());
    println!("---------------------------------------------------------------------------");
}



