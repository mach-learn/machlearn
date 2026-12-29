//! Support vector machines with linear and nonlinear kernels.

mod classifier;
mod kernel;
mod regressor;
mod solver;

pub use classifier::{FittedSupportVectorClassifier, SupportVectorClassifier};
pub use kernel::{Gamma, Kernel};
pub use regressor::{FittedSupportVectorRegressor, SupportVectorRegressor};
