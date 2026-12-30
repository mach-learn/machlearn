//! Sequential minimal optimization with the second-order working-set choice
//! of Fan, Chen, and Lin (2005), as used by LIBSVM.

use std::collections::VecDeque;
use std::rc::Rc;

use ndarray::ArrayView2;

use super::Kernel;
use machlearn_core::core::{MlError, Result};

/// Kernel values kept in memory at most, about 200 MB.
const CACHE_VALUES: usize = 25_000_000;
/// Stands in for a non-positive curvature along the chosen direction.
const TAU: f64 = 1.0e-12;

/// Computes rows of the kernel matrix among selected records, keeping the
/// most recently computed ones.
struct KernelRows<'a> {
    records: ArrayView2<'a, f64>,
    rows: &'a [usize],
    kernel: Kernel,
    cache: Vec<Option<Rc<[f64]>>>,
    order: VecDeque<usize>,
    capacity: usize,
}

impl KernelRows<'_> {
    fn row(&mut self, index: usize) -> Result<Rc<[f64]>> {
        if let Some(row) = &self.cache[index] {
            return Ok(Rc::clone(row));
        }
        let record = self.records.row(self.rows[index]);
        let row: Rc<[f64]> = self
            .rows
            .iter()
            .map(|&other| self.kernel.evaluate(record, self.records.row(other)))
            .collect();
        if let Some(column) = row.iter().position(|value| !value.is_finite()) {
            return Err(MlError::NonFiniteKernel {
                first_row: self.rows[index],
                second_row: self.rows[column],
            });
        }
        if self.order.len() == self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.cache[oldest] = None;
            }
        }
        self.order.push_back(index);
        self.cache[index] = Some(Rc::clone(&row));
        Ok(row)
    }
}

/// The dual problem
/// `min 0.5 a'Qa + linear'a` subject to `signs'a = 0` and `0 <= a <= upper`,
/// where `Q[s][t] = signs[s] * signs[t] * K[s % n][t % n]` and `n` is the
/// number of records. Classification has one variable per record and
/// regression two.
pub(crate) struct Problem<'a> {
    pub records: ArrayView2<'a, f64>,
    pub rows: &'a [usize],
    pub kernel: Kernel,
    pub signs: Vec<f64>,
    pub linear: Vec<f64>,
    pub upper: Vec<f64>,
}

pub(crate) struct Solution {
    pub alphas: Vec<f64>,
    /// The constant added to the kernel expansion.
    pub intercept: f64,
    pub iterations: usize,
}

pub(crate) fn solve(
    problem: Problem<'_>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Solution> {
    let Problem {
        records,
        rows,
        kernel,
        signs,
        linear,
        upper,
    } = problem;
    let count = rows.len();
    let size = signs.len();
    let diagonal: Vec<f64> = rows
        .iter()
        .map(|&row| kernel.evaluate(records.row(row), records.row(row)))
        .collect();
    let mut kernel_rows = KernelRows {
        records,
        rows,
        kernel,
        cache: vec![None; count],
        order: VecDeque::new(),
        capacity: (CACHE_VALUES / count).max(2),
    };

    let mut alphas = vec![0.0_f64; size];
    let mut gradient = linear;
    let mut iterations = 0;

    let state = |alphas: &[f64], gradient: &[f64], kernel_rows: &mut KernelRows<'_>| {
        select(
            &signs,
            &upper,
            &diagonal,
            alphas,
            gradient,
            kernel_rows,
            tolerance,
        )
    };
    while let Some((i, j, row_i)) = state(&alphas, &gradient, &mut kernel_rows)? {
        if iterations == max_iterations {
            return Err(MlError::OptimizationDidNotConverge { iterations });
        }
        iterations += 1;

        let row_j = kernel_rows.row(j % count)?;
        let curvature = curvature(diagonal[i % count], diagonal[j % count], row_i[j % count]);
        // Move `signs[i] * alphas[i]` up and `signs[j] * alphas[j]` down by
        // the same step, which keeps the equality constraint.
        let step = (-signs[i] * gradient[i] + signs[j] * gradient[j]) / curvature;
        let room_i = if signs[i] > 0.0 {
            upper[i] - alphas[i]
        } else {
            alphas[i]
        };
        let room_j = if signs[j] > 0.0 {
            alphas[j]
        } else {
            upper[j] - alphas[j]
        };
        let step = step.min(room_i).min(room_j);

        let old_i = alphas[i];
        let old_j = alphas[j];
        alphas[i] += signs[i] * step;
        alphas[j] -= signs[j] * step;
        // Land exactly on a bound, so that it is recognized as one.
        if step >= room_i {
            alphas[i] = if signs[i] > 0.0 { upper[i] } else { 0.0 };
        }
        if step >= room_j {
            alphas[j] = if signs[j] > 0.0 { 0.0 } else { upper[j] };
        }

        let change_i = signs[i] * (alphas[i] - old_i);
        let change_j = signs[j] * (alphas[j] - old_j);
        for t in 0..size {
            gradient[t] += signs[t] * (row_i[t % count] * change_i + row_j[t % count] * change_j);
        }
    }

    Ok(Solution {
        intercept: intercept(&signs, &alphas, &gradient, &upper),
        alphas,
        iterations,
    })
}

/// Averages the optimality condition over the variables strictly inside their
/// bounds, or takes the middle of the feasible interval when there are none.
fn intercept(signs: &[f64], alphas: &[f64], gradient: &[f64], upper: &[f64]) -> f64 {
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    let mut free_sum = 0.0;
    let mut free_count = 0_u32;
    let mut free_total = 0.0_f64;
    for t in 0..signs.len() {
        let value = signs[t] * gradient[t];
        let at_upper = alphas[t] >= upper[t];
        if at_upper || alphas[t] <= 0.0 {
            if at_upper == (signs[t] < 0.0) {
                lowest = lowest.min(value);
            } else {
                highest = highest.max(value);
            }
        } else {
            free_sum += value;
            free_total += 1.0;
            free_count = free_count.saturating_add(1);
        }
    }
    let rho = if free_count > 0 {
        free_sum / free_total
    } else {
        f64::midpoint(lowest, highest)
    };
    -rho
}

/// The two variables to optimize next, with the kernel row of the first.
type WorkingSet = (usize, usize, Rc<[f64]>);

/// Chooses the variables to optimize next, or `None` when the optimality
/// conditions hold to within `tolerance`.
fn select(
    signs: &[f64],
    upper: &[f64],
    diagonal: &[f64],
    alphas: &[f64],
    gradient: &[f64],
    kernel_rows: &mut KernelRows<'_>,
    tolerance: f64,
) -> Result<Option<WorkingSet>> {
    let count = diagonal.len();
    // The first variable is the one that violates optimality the most.
    let mut maximum = f64::NEG_INFINITY;
    let mut first = None;
    for t in 0..signs.len() {
        let can_rise = if signs[t] > 0.0 {
            alphas[t] < upper[t]
        } else {
            alphas[t] > 0.0
        };
        let value = -signs[t] * gradient[t];
        if can_rise && value >= maximum {
            maximum = value;
            first = Some(t);
        }
    }
    let Some(i) = first else { return Ok(None) };
    let row_i = kernel_rows.row(i % count)?;

    // The second gives the largest decrease of the quadratic model.
    let mut minimum = f64::INFINITY;
    let mut best = 0.0;
    let mut second = None;
    for t in 0..signs.len() {
        let can_fall = if signs[t] > 0.0 {
            alphas[t] > 0.0
        } else {
            alphas[t] < upper[t]
        };
        if !can_fall {
            continue;
        }
        let value = -signs[t] * gradient[t];
        minimum = minimum.min(value);
        let difference = maximum - value;
        if difference > 0.0 {
            let curvature = curvature(diagonal[i % count], diagonal[t % count], row_i[t % count]);
            let decrease = -(difference * difference) / curvature;
            if decrease <= best {
                best = decrease;
                second = Some(t);
            }
        }
    }
    if maximum - minimum < tolerance {
        return Ok(None);
    }
    Ok(second.map(|j| (i, j, row_i)))
}

/// The second derivative of the objective along the direction of a pair.
fn curvature(first: f64, second: f64, cross: f64) -> f64 {
    let curvature = first + second - 2.0 * cross;
    if curvature > 0.0 { curvature } else { TAU }
}
