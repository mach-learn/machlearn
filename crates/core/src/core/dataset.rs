use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::core::{MlError, Result, validate_features, validate_features_allow_nan};

/// A validated dense feature matrix paired with one target per sample.
///
/// Features are represented as `f64` for the initial API. Targets are generic,
/// allowing regression values, integer class labels, or application-specific
/// label types.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dataset<Target = f64> {
    records: Array2<f64>,
    targets: Array1<Target>,
}

impl<Target> Dataset<Target> {
    /// Creates a dataset after validating its dimensions and feature values.
    ///
    /// # Errors
    ///
    /// Returns an error when the dataset has no samples or features, when its
    /// target count differs from its row count, or when a feature is not finite.
    pub fn new(records: Array2<f64>, targets: Array1<Target>) -> Result<Self> {
        validate_features(records.view())?;
        validate_target_count(records.nrows(), targets.len())?;
        Ok(Self { records, targets })
    }

    /// Returns a read-only view of the feature matrix.
    #[must_use]
    pub fn records(&self) -> ArrayView2<'_, f64> {
        self.records.view()
    }

    /// Returns a read-only view of the target vector.
    #[must_use]
    pub fn targets(&self) -> ArrayView1<'_, Target> {
        self.targets.view()
    }

    /// Returns the number of samples in the dataset.
    #[must_use]
    pub fn n_samples(&self) -> usize {
        self.records.nrows()
    }

    /// Returns the number of features in the dataset.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.records.ncols()
    }

    /// Returns `(samples, features)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.records.dim()
    }

    /// Consumes the dataset and returns its feature and target arrays.
    #[must_use]
    pub fn into_parts(self) -> (Array2<f64>, Array1<Target>) {
        (self.records, self.targets)
    }
}

/// A dense feature matrix in which `NaN` marks a missing value, paired with one
/// target per sample.
///
/// This is [`Dataset`] without the requirement that every feature is known.
/// Infinite features are still rejected, and targets cannot be missing. Only
/// estimators that say how they treat missing values can be fitted on it, such
/// as histogram gradient boosting, or a pipeline that starts by imputing them.
///
/// ```
/// use machlearn_core::core::DatasetWithMissing;
/// use ndarray::array;
///
/// let dataset = DatasetWithMissing::new(array![[1.0], [f64::NAN]], array![2.0, 4.0])?;
/// assert_eq!(dataset.shape(), (2, 1));
/// # Ok::<(), machlearn_core::core::MlError>(())
/// ```
#[derive(Clone, Debug)]
pub struct DatasetWithMissing<Target = f64> {
    records: Array2<f64>,
    targets: Array1<Target>,
}

impl<Target> DatasetWithMissing<Target> {
    /// Creates a dataset after validating its dimensions and feature values.
    ///
    /// # Errors
    ///
    /// Returns an error when the dataset has no samples or features, when its
    /// target count differs from its row count, or when a feature is infinite.
    pub fn new(records: Array2<f64>, targets: Array1<Target>) -> Result<Self> {
        validate_features_allow_nan(records.view())?;
        validate_target_count(records.nrows(), targets.len())?;
        Ok(Self { records, targets })
    }

    /// Returns a read-only view of the feature matrix.
    #[must_use]
    pub fn records(&self) -> ArrayView2<'_, f64> {
        self.records.view()
    }

    /// Returns a read-only view of the target vector.
    #[must_use]
    pub fn targets(&self) -> ArrayView1<'_, Target> {
        self.targets.view()
    }

    /// Returns the number of samples in the dataset.
    #[must_use]
    pub fn n_samples(&self) -> usize {
        self.records.nrows()
    }

    /// Returns the number of features in the dataset.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.records.ncols()
    }

    /// Returns `(samples, features)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.records.dim()
    }

    /// Consumes the dataset and returns its feature and target arrays.
    #[must_use]
    pub fn into_parts(self) -> (Array2<f64>, Array1<Target>) {
        (self.records, self.targets)
    }
}

/// Rows of features and targets that can be split, cross-validated, and
/// searched over.
///
/// [`Dataset`] and [`DatasetWithMissing`] implement this, so the
/// model-selection functions accept either.
pub trait Samples: Sized {
    /// The type of one target.
    type Target;

    /// Returns a read-only view of the feature matrix.
    fn records(&self) -> ArrayView2<'_, f64>;

    /// Returns a read-only view of the target vector.
    fn targets(&self) -> ArrayView1<'_, Self::Target>;

    /// Returns a copy holding the rows at `indices`, in that order.
    ///
    /// # Errors
    ///
    /// Returns an error when `indices` is empty.
    ///
    /// # Panics
    ///
    /// Panics when an index is out of bounds.
    fn select_rows(&self, indices: &[usize]) -> Result<Self>;

    /// Returns the number of samples.
    fn n_samples(&self) -> usize {
        self.records().nrows()
    }

    /// Returns the number of features.
    fn n_features(&self) -> usize {
        self.records().ncols()
    }
}

macro_rules! impl_samples {
    ($data:ident) => {
        impl<Target: Clone> Samples for $data<Target> {
            type Target = Target;

            fn records(&self) -> ArrayView2<'_, f64> {
                Self::records(self)
            }

            fn targets(&self) -> ArrayView1<'_, Target> {
                Self::targets(self)
            }

            fn select_rows(&self, indices: &[usize]) -> Result<Self> {
                Self::new(
                    self.records.select(Axis(0), indices),
                    self.targets.select(Axis(0), indices),
                )
            }
        }
    };
}

impl_samples!(Dataset);
impl_samples!(DatasetWithMissing);

fn validate_target_count(feature_rows: usize, target_count: usize) -> Result<()> {
    if feature_rows != target_count {
        return Err(MlError::MismatchedSampleCount {
            feature_rows,
            target_count,
        });
    }
    Ok(())
}
