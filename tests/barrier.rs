use std::fmt::Debug;

use ipm::{
    ConvexConstraints, CostFunction, Gradient, Hessian, LinearConstraints,
    alg::{
        descent::newton::NewtonsMethod,
        ipm::{InteriorPointMethod, barrier::BarrierMethod},
        line_search::guarded::GuardedLineSearch,
    },
};
use nalgebra::{DMatrix, DVector, Dyn, Matrix, RawStorage, SquareMatrix, StorageMut, Vector};

/// Linear cost `c^T x`, constraints `sign * c^T x + offset <= 0`.
/// With `matrix` set, `x` is a 2x2 matrix that must satisfy `x - I > 0`.
struct Toy {
    cost: Vec<f64>,
    bounds: [(f64, f64); 2], // (sign, offset)
    matrix: bool,
}

impl Toy {
    fn c(&self) -> DVector<f64> {
        DVector::from_vec(self.cost.clone())
    }
}

impl CostFunction for Toy {
    type F = f64;
    fn cost<S>(&mut self, p: &Vector<f64, Dyn, S>, out: &mut f64)
    where
        S: RawStorage<f64, Dyn> + Debug,
    {
        *out = self.cost.iter().zip(p.iter()).map(|(c, x)| c * x).sum();
    }
    fn dims(&self) -> usize {
        self.cost.len()
    }
}

impl Gradient for Toy {
    fn gradient<S1, S2>(&mut self, _: &Vector<f64, Dyn, S1>, out: &mut Vector<f64, Dyn, S2>)
    where
        S1: RawStorage<f64, Dyn> + Debug,
        S2: StorageMut<f64, Dyn> + Debug,
    {
        out.copy_from(&self.c());
    }
}

impl Hessian for Toy {
    fn hessian<S1, S2>(&mut self, _: &Vector<f64, Dyn, S1>, out: &mut Matrix<f64, Dyn, Dyn, S2>)
    where
        S1: RawStorage<f64, Dyn> + Debug,
        S2: StorageMut<f64, Dyn, Dyn> + Debug,
    {
        out.fill(0.0);
    }
}

impl LinearConstraints for Toy {
    fn num_linear_constraints(&self) -> usize {
        0
    }
    fn mat_a<S>(&self, _: &mut Matrix<f64, Dyn, Dyn, S>)
    where
        S: StorageMut<f64, Dyn, Dyn>,
    {
    }
    fn vec_b<S>(&self, _: &mut Vector<f64, Dyn, S>)
    where
        S: StorageMut<f64, Dyn>,
    {
    }
}

impl ConvexConstraints for Toy {
    fn num_convex_constraints(&self) -> usize {
        self.bounds.len()
    }
    fn convex_constraints<S>(&self, p: &Vector<f64, Dyn, S>, out: &mut [f64])
    where
        S: RawStorage<f64, Dyn> + Debug,
    {
        let v: f64 = self.cost.iter().zip(p.iter()).map(|(c, x)| c * x).sum();
        for (o, (sign, offset)) in out.iter_mut().zip(self.bounds) {
            *o = sign * v + offset;
        }
    }
    fn convex_gradients<S1, S2>(
        &self,
        _: &Vector<f64, Dyn, S1>,
        out: &mut [Vector<f64, Dyn, S2>],
    ) where
        S1: RawStorage<f64, Dyn> + Debug,
        S2: StorageMut<f64, Dyn> + Debug,
    {
        for (o, (sign, _)) in out.iter_mut().zip(self.bounds) {
            o.copy_from(&(self.c() * sign));
        }
    }
    fn convex_hessians<S1, S2>(
        &self,
        _: &Vector<f64, Dyn, S1>,
        _: &mut [Matrix<f64, Dyn, Dyn, S2>],
    ) where
        S1: RawStorage<f64, Dyn> + Debug,
        S2: StorageMut<f64, Dyn, Dyn> + Debug,
    {
    }
    fn matrix_constraints<S1, S2>(
        &self,
        p: &Vector<f64, Dyn, S1>,
        out: &mut SquareMatrix<f64, Dyn, S2>,
    ) where
        S1: RawStorage<f64, Dyn> + Debug,
        S2: StorageMut<f64, Dyn, Dyn> + Debug,
    {
        if self.matrix {
            let n = DMatrix::from_iterator(2, 2, p.iter().copied());
            out.copy_from(&(n - DMatrix::identity(2, 2)));
        }
    }
    fn matrix_constraint_size(&self) -> usize {
        if self.matrix { 2 } else { 0 }
    }
    fn matrix_contraints_range(&self) -> std::ops::Range<usize> {
        if self.matrix { 0..4 } else { 0..0 }
    }
}

fn solve(problem: &mut Toy, x0: &[f64]) -> DVector<f64> {
    let ls = GuardedLineSearch::new(0.3, 0.7).unwrap();
    let center = NewtonsMethod::new(1e-8, ls, 16, 128).unwrap();
    let barrier = BarrierMethod::new(1.0, 10.0, 1e-7, center).unwrap();
    barrier
        .optimize(problem, &DVector::from_column_slice(x0))
        .unwrap()
        .arg
}

#[test]
fn lp_converges() {
    // min x subject to 1 <= x <= 10
    let mut p = Toy { cost: vec![1.0], bounds: [(-1.0, 1.0), (1.0, -10.0)], matrix: false };
    let x = solve(&mut p, &[3.0]);
    assert!((x[0] - 1.0).abs() < 1e-5, "{x}");
}

#[test]
fn matrix_constraint_respected() {
    // min trace(N) subject to N - I > 0 and 0 <= trace(N) <= 100
    let mut p = Toy { cost: vec![1.0, 0.0, 0.0, 1.0], bounds: [(1.0, -100.0), (-1.0, 0.0)], matrix: true };
    let x = solve(&mut p, &[3.0, 0.0, 0.0, 3.0]);
    for (got, want) in x.iter().zip([1.0, 0.0, 0.0, 1.0]) {
        assert!((got - want).abs() < 1e-4, "{x}");
    }
}
