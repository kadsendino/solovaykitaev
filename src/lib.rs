pub mod basic_approx;
pub mod instruction_set;
pub mod sk_result;
use instruction_set::InstructionSet;
use basic_approx::BasicApproximation;

pub mod labeled_gate;
use labeled_gate::LabeledGate;

pub mod utils;
use utils::{dagger, inverse_array, distance, vec_to_gate, axis , su2_from_axis_angle, to_su2};

use logosq::ndarray::Array2;
use logosq::num_complex::Complex64;

use logosq::MatrixGate;

use crate::{sk_result::SKResult, utils::{cross3, norm3, optimize_circuit}};

use rayon::prelude::*;
use std::collections::HashSet;

pub struct SolovayKitaev {
    instruction_set : InstructionSet,
    basic_approximations : Vec<BasicApproximation>,
}

impl SolovayKitaev {
    /// Creates a new [`SolovayKitaev`].
    pub fn new(instruction_set: InstructionSet, l0 : u64) -> Self {
        let basic_approximations : Vec<BasicApproximation> = vec![];
        let mut new_self : SolovayKitaev = Self { instruction_set , basic_approximations};
        new_self.generate_basic_approximations(l0);
        new_self
    }

    /// runs the SolovayKitaev Algortihm to get a Sequence with error < epsilon for gate U
    pub fn sk_target(&mut self, u : LabeledGate, epsilon:f64) -> SKResult {
        let l0:u64 = 0;
        self.basic_approximations = vec![];
        self.generate_basic_approximations(l0);
        let mut result = self.run(u.clone(), 0);
        let mut current_epsilon = distance(u.matrix(), vec_to_gate(&result).matrix());
        let mut count = 0;
        println!("Iteration: {} - Depth: {} - EPSILON: {}",count,0,current_epsilon);
        while current_epsilon > epsilon {
            self.expand_basic_approximation(1);
            let mut depth:u64 = 0;
            result = self.run(u.clone(), depth);
            let mut prev_epsilon : f64 = f64::INFINITY;
            current_epsilon = distance(u.matrix(), vec_to_gate(&result).matrix());
            println!("Iteration: {} - Depth: {} - EPSILON: {}",count,depth,current_epsilon);
            while current_epsilon < prev_epsilon && current_epsilon > epsilon{
                depth+=1;
                result = self.run(u.clone(), depth);
                prev_epsilon = current_epsilon;
                current_epsilon = distance(u.matrix(), vec_to_gate(&result).matrix());
                println!("Iteration: {} - Depth: {} - EPSILON: {}",count,depth,current_epsilon);
            }
            count+=1;
        }
        SKResult::new(u,result)
    }

    /// This function run the sk algortihm with a given recursion degree called depth.
    pub fn sk(&mut self, u : LabeledGate, depth:u64) -> SKResult {
        let result : Vec<LabeledGate> = self.run(u.clone() , depth);
        SKResult::new(u,result)
    }

    /// the actual function wich runs the sk algortihm (no wrapper)
    pub fn run(&mut self,u: LabeledGate, depth:u64) -> Vec<LabeledGate> {
        if depth == 0 {
            let result = self.calculate_basic_approximation(u);

            return result;
        }
        let u_n = self.run(u.clone(), depth-1);
        let difference_gate: LabeledGate = LabeledGate::new(MatrixGate { matrix: u.matrix().dot(&dagger(vec_to_gate(&u_n).matrix())) }, u.label());
        let (v,w) : (LabeledGate,LabeledGate) = self.gc_decompose(&difference_gate);

        let v_seq = self.run(v.clone(), depth - 1);
        let w_seq = self.run(w.clone(), depth - 1);

        // let zero = Array2::from_shape_vec((2, 2), vec![
                // Complex64::new(1.0,  0.0), Complex64::new(0.0,  0.0),
                // Complex64::new(0.0,  0.0), Complex64::new(1.0,  0.0),
                // ]).unwrap();

        // return V*W*V†*W†*U_n-1
        let mut result = Vec::new();
        result.extend(v_seq.clone());
        result.extend(w_seq.clone());
        result.extend(inverse_array(&v_seq));
        result.extend(inverse_array(&w_seq));
        result.extend(u_n.clone());

        result
    }

    pub fn gc_decompose(&self, u: &LabeledGate) -> (LabeledGate, LabeledGate) {
        let mat = &to_su2(u.matrix());

        // calculate rotation angle theta from U
        // tr(U) = 2*cos(theta/2) follows from the explicit matrix form of R_n(theta)
        // in Nielsen & Chuang (2000), eq. (4.8), p.175,
        let cos_half_theta = ((mat[[0,0]].re + mat[[1,1]].re) / 2.0).clamp(-1.0, 1.0);
        let theta = 2.0 * cos_half_theta.acos();
        let p_axis = axis(mat);

        // solve for phi such that sin(theta/2) = 2*sin^2(phi/2)*sqrt(1 - sin^4(phi/2))
        let phi = {
            let sin4 = (1.0 - (theta / 2.0).cos()) / 2.0;
            let phi_over_2 = sin4.sqrt().sqrt().asin(); // s = sin(phi/2)
            phi_over_2 * 2.0
        };

        // build V = Rx(phi), W = Ry(phi)
        // Rx(phi) = [[cos(phi/2), -i*sin(phi/2)], [-i*sin(phi/2), cos(phi/2)]]
        // Ry(phi) = [[cos(phi/2), -sin(phi/2)],   [ sin(phi/2),   cos(phi/2)]]
        // in Nielsen & Chuang (2000), ex. (4.1), p.173,
        let c = Complex64::new((phi / 2.0).cos(), 0.0);
        let i_s = Complex64::new(0.0, -(phi / 2.0).sin());
        let s = Complex64::new((phi / 2.0).sin(), 0.0);
        let v_mat = Array2::from_shape_vec((2, 2), vec![c, i_s, i_s, c]).unwrap();
        let w_mat = Array2::from_shape_vec((2, 2), vec![c, -s, s, c]).unwrap();

        // compute S such that U = S*(V*W*V†*W†)*S†
        let comm = v_mat.dot(&w_mat).dot(&dagger(&v_mat)).dot(&dagger(&w_mat));
        let n = axis(&comm);

        // S is the rotation that carries n̂ onto p̂.
        //   angle = arccos(n̂ · p̂)
        //   axis  = (n̂ × p̂) / |n̂ × p̂|
        // Degenerate cases (n̂ × p̂ = 0):
        //   n̂ = +p̂: S = I
        //   n̂ = -p̂: S = rotation by π about any k̂ ⟂ n̂
        let dot = (n[0]*p_axis[0] + n[1]*p_axis[1] + n[2]*p_axis[2]).clamp(-1.0, 1.0);
        let cross = cross3(&n, &p_axis);
        let cross_norm = norm3(&cross);

        let s_mat = if cross_norm >= 1e-10 {
            let ax = [cross[0]/cross_norm, cross[1]/cross_norm, cross[2]/cross_norm];
            su2_from_axis_angle(&ax, dot.acos())
        } else if dot > 0.0 {
            Array2::eye(2).mapv(|x: f64| Complex64::new(x, 0.0))
        } else {
            let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
            let e = if ax <= ay && ax <= az {
                [1.0, 0.0, 0.0]
            } else if ay <= az {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            let k = cross3(&n, &e);
            let k_norm = norm3(&k);
            su2_from_axis_angle(
                &[k[0]/k_norm, k[1]/k_norm, k[2]/k_norm],
                std::f64::consts::PI,
            )
        };

        // V_tilde = S*V*S†,  W_tilde = S*W*S†
        let v_tilde_mat = s_mat.dot(&v_mat).dot(&dagger(&s_mat));
        let w_tilde_mat = s_mat.dot(&w_mat).dot(&dagger(&s_mat));

        let v_tilde = LabeledGate::new(
            MatrixGate::new(v_tilde_mat),
            &format!("V_tilde({})", u.label()),
        );
        let w_tilde = LabeledGate::new(
            MatrixGate::new(w_tilde_mat),
            &format!("W_tilde({})", u.label()),
        );

        (v_tilde, w_tilde)
    }

    /// calculates basic approximation with the smallest distance to given gate.
    pub fn calculate_basic_approximation(&self, u: LabeledGate) -> Vec<LabeledGate> {
        let u_matrix = u.matrix();

        let best_approximation: &BasicApproximation = self
            .basic_approximations()
            .par_iter()
            .min_by(|a, b| {
                let dist_a = distance(u_matrix, a.matrix());
                let dist_b = distance(u_matrix, b.matrix());
                dist_a.partial_cmp(&dist_b).unwrap()
            })
            .unwrap();

        best_approximation.gates().to_vec()
    }

    /// Returns a reference to the basic approximations of this [`SolovayKitaev`].
    pub fn basic_approximations(&self) -> &[BasicApproximation] {
        &self.basic_approximations
    }

    /// Sets the basic approximations of this [`SolovayKitaev`].
    pub fn set_basic_approximations(&mut self, basic_approximations: Vec<BasicApproximation>) {
        self.basic_approximations = basic_approximations;
    }

    /// This function generates the basic basic_approximations based on the length l0. 
    /// This length determines the maximium number of gates used.
    pub fn generate_basic_approximations(&mut self, l0: u64) {
        self.basic_approximations = vec![BasicApproximation::new(vec![])];

        // single gates from instructions
        self.basic_approximations.extend(
            self.instruction_set.instructions()
                .iter()
                .map(|gate| BasicApproximation::new(vec![gate.clone()])),
        );

        let mut start : usize = 1;
        let mut end   : usize = self.basic_approximations.len();
        let mut seen : HashSet<Vec<LabeledGate>> = self.basic_approximations[start..end]
            .iter()
            .map(|a| a.gates().to_vec())
            .collect();

        for _ in 1..l0 {
            let current = &self.basic_approximations[start..end];

            // parallel: each thread produces its own local Vec
            let mut next: Vec<BasicApproximation> = current
                .par_iter()
                .flat_map_iter(|approx| {
                    self.instruction_set.instructions().iter().filter_map(move |gate| {
                        let expected_len = approx.gates().len() + 1;
                        let mut new_gates = Vec::with_capacity(expected_len);
                        new_gates.extend_from_slice(approx.gates());
                        new_gates.push(gate.clone());

                        let optimized = optimize_circuit(new_gates);
                        (optimized.len() >= expected_len)
                            .then(|| BasicApproximation::new(optimized))
                    })
                })
                .collect();

            next.retain(|a| seen.insert(a.gates().to_vec()));

            start = self.basic_approximations.len();
            self.basic_approximations.extend(next);
            end = self.basic_approximations.len();
        }
    }

    fn expand_basic_approximation(&mut self, expansion: u64) {
        let mut start : usize = 1;
        let mut end   : usize = self.basic_approximations.len();
        let mut seen : HashSet<Vec<LabeledGate>> = self.basic_approximations[start..end]
            .iter()
            .map(|a| a.gates().to_vec())
            .collect();

        for _ in 0..expansion {
            let current = &self.basic_approximations[start..end];

            // parallel: each thread produces its own local Vec
            let mut next: Vec<BasicApproximation> = current
                .par_iter()
                .flat_map_iter(|approx| {
                    self.instruction_set.instructions().iter().filter_map(move |gate| {
                        let expected_len = approx.gates().len() + 1;
                        let mut new_gates = Vec::with_capacity(expected_len);
                        new_gates.extend_from_slice(approx.gates());
                        new_gates.push(gate.clone());

                        let optimized = optimize_circuit(new_gates);
                        (optimized.len() >= expected_len)
                            .then(|| BasicApproximation::new(optimized))
                    })
                })
                .collect();

            next.retain(|a| seen.insert(a.gates().to_vec()));

            start = self.basic_approximations.len();
            self.basic_approximations.extend(next);
            end = self.basic_approximations.len();
        }
    }
}

