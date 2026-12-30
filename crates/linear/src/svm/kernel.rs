// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{ArrayView1, ArrayView2};

use machlearn_core::core::{MlError, Result};

/// The width coefficient of the nonlinear kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Gamma {
    /// `1 / (n_features * variance)`, where the variance is taken over every
    /// value of the training matrix. A constant matrix uses one.
    #[default]
    Scale,
    /// `1 / n_features`.
    Auto,
    /// A fixed positive value.
    Value(f64),
}

/// The similarity between two rows, which decides the shape of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Kernel {
    /// `a · b`.
    Linear,
    /// The radial basis function, `exp(-gamma * |a - b|²)`.
    Rbf {
        /// Width coefficient.
        gamma: Gamma,
    },
    /// `(gamma * a · b + coef0) ^ degree`.
    Polynomial {
        /// Width coefficient.
        gamma: Gamma,
        /// Power, at least one.
        degree: u32,
        /// Constant term.
        coef0: f64,
    },
    /// `tanh(gamma * a · b + coef0)`.
    ///
    /// This is not positive semi-definite for every choice of parameters, so
    /// the fitted model is then only a local solution.
    Sigmoid {
        /// Width coefficient.
        gamma: Gamma,
        /// Constant term.
        coef0: f64,
    },
}

impl Default for Kernel {
    fn default() -> Self {
        Self::Rbf {
            gamma: Gamma::Scale,
        }
    }
}

impl Kernel {
    /// Checks the parameters and replaces `gamma` rules with the number they
    /// give for `records`, restricted to `rows`.
    pub(crate) fn resolve(self, records: ArrayView2<'_, f64>, rows: &[usize]) -> Result<Self> {
        let resolve_gamma = |gamma: Gamma| -> Result<Gamma> {
            #[allow(clippy::cast_precision_loss)]
            let features = records.ncols() as f64;
            let value = match gamma {
                Gamma::Value(value) => value,
                Gamma::Auto => 1.0 / features,
                Gamma::Scale => {
                    #[allow(clippy::cast_precision_loss)]
                    let count = (rows.len() * records.ncols()) as f64;
                    let values = || rows.iter().flat_map(|&row| records.row(row).to_vec());
                    let mean = values().sum::<f64>() / count;
                    let variance =
                        values().map(|value| (value - mean).powi(2)).sum::<f64>() / count;
                    if variance > 0.0 {
                        1.0 / (features * variance)
                    } else {
                        1.0
                    }
                }
            };
            if value.is_finite() && value > 0.0 {
                Ok(Gamma::Value(value))
            } else {
                Err(MlError::InvalidGamma(value))
            }
        };
        let check_coef0 = |coef0: f64| {
            if coef0.is_finite() {
                Ok(coef0)
            } else {
                Err(MlError::InvalidKernelCoefficient(coef0))
            }
        };

        Ok(match self {
            Self::Linear => Self::Linear,
            Self::Rbf { gamma } => Self::Rbf {
                gamma: resolve_gamma(gamma)?,
            },
            Self::Polynomial {
                gamma,
                degree,
                coef0,
            } => {
                if degree == 0 {
                    return Err(MlError::InvalidDegree(0));
                }
                Self::Polynomial {
                    gamma: resolve_gamma(gamma)?,
                    degree,
                    coef0: check_coef0(coef0)?,
                }
            }
            Self::Sigmoid { gamma, coef0 } => Self::Sigmoid {
                gamma: resolve_gamma(gamma)?,
                coef0: check_coef0(coef0)?,
            },
        })
    }

    /// Evaluates a resolved kernel.
    pub(crate) fn evaluate(self, a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
        // `resolve` has replaced every rule with a value.
        let value = |gamma: Gamma| match gamma {
            Gamma::Value(value) => value,
            Gamma::Scale | Gamma::Auto => f64::NAN,
        };
        match self {
            Self::Linear => a.dot(&b),
            Self::Rbf { gamma } => {
                let distance: f64 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum();
                (-value(gamma) * distance).exp()
            }
            Self::Polynomial {
                gamma,
                degree,
                coef0,
            } => {
                let base = value(gamma) * a.dot(&b) + coef0;
                i32::try_from(degree).map_or(f64::INFINITY, |degree| base.powi(degree))
            }
            Self::Sigmoid { gamma, coef0 } => (value(gamma) * a.dot(&b) + coef0).tanh(),
        }
    }
}
