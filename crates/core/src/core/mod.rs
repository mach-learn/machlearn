mod dataset;
#[cfg(feature = "serde")]
mod envelope;
mod error;
mod traits;
mod validation;
mod weights;

pub use dataset::{Dataset, DatasetWithMissing, Samples};
#[cfg(feature = "serde")]
pub use envelope::{ENVELOPE_VERSION, ModelEnvelope};
pub use error::{MlError, Result};
pub use traits::{Fit, FitWeighted, Predict, PredictProbabilities, Transform};
pub use validation::{
    validate_feature_count, validate_feature_shape, validate_features, validate_features_allow_nan,
};
pub use weights::{ClassWeight, sample_weights_by_class, validate_sample_weights, weighted_rows};
