//! Histogram-based gradient boosting: features are binned once, so each split
//! is found from per-bin sums instead of sorted rows.

mod binning;
mod boosting;
mod classifier;
mod grower;
mod regressor;
mod settings;

pub use classifier::{FittedHistGradientBoostingClassifier, HistGradientBoostingClassifier};
pub use regressor::{FittedHistGradientBoostingRegressor, HistGradientBoostingRegressor};
pub use settings::EarlyStopping;
