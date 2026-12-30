// `ArrayView2` is a lightweight view descriptor; accepting it by value avoids
// requiring callers to borrow a temporary view.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array2, ArrayView2, Axis};

use super::{FittedTransformer, TransformerEstimator};
use machlearn_core::core::{MlError, Result, Transform, validate_feature_count, validate_features};

/// Configures one-hot encoding of the categorical columns of a feature matrix.
///
/// Every input column is treated as categorical, and each distinct number in
/// it is one category. Use it in a [`ColumnTransformer`] to encode only some
/// columns. To encode a single list of labels of any ordered type, use
/// [`OneHotEncoder`] instead.
///
/// The output holds one indicator column per category: the categories of the
/// first input column in ascending order, then those of the second, and so on.
///
/// ```
/// use machlearn_preprocessing::preprocessing::ColumnOneHotEncoder;
/// use ndarray::array;
///
/// let records = array![[2.0, 10.0], [1.0, 10.0]];
/// let fitted = ColumnOneHotEncoder::new().fit(records.view())?;
///
/// assert_eq!(
///     fitted.transform(records.view())?,
///     array![[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]]
/// );
/// # Ok::<(), machlearn_core::core::MlError>(())
/// ```
///
/// [`ColumnTransformer`]: super::ColumnTransformer
/// [`OneHotEncoder`]: super::OneHotEncoder
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnOneHotEncoder {
    drop_first: bool,
    ignore_unknown: bool,
}

impl ColumnOneHotEncoder {
    /// Creates an encoder that keeps every category and rejects categories it
    /// did not see during fitting.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            drop_first: false,
            ignore_unknown: false,
        }
    }

    /// Sets whether each input column's first category has no indicator
    /// column, which avoids collinearity with an intercept term.
    #[must_use]
    pub const fn with_drop_first(mut self, drop_first: bool) -> Self {
        self.drop_first = drop_first;
        self
    }

    /// Sets whether a category not seen during fitting is encoded as all
    /// zeros instead of being an error.
    ///
    /// This helps in cross-validation, where a rare category may be missing
    /// from a training fold. Together with [`Self::with_drop_first`], an
    /// unknown category cannot be told apart from the first one.
    #[must_use]
    pub const fn with_ignore_unknown(mut self, ignore_unknown: bool) -> Self {
        self.ignore_unknown = ignore_unknown;
        self
    }

    /// Learns the sorted categories of every column.
    ///
    /// # Errors
    ///
    /// Returns an error when `records` is empty or contains a non-finite
    /// value. Fill in missing categories first, for example with
    /// [`SimpleImputer`](super::SimpleImputer).
    pub fn fit(&self, records: ArrayView2<'_, f64>) -> Result<FittedColumnOneHotEncoder> {
        validate_features(records)?;
        let categories = records
            .axis_iter(Axis(1))
            .map(|column| {
                let mut categories: Vec<f64> = column.iter().copied().map(normalize).collect();
                categories.sort_unstable_by(f64::total_cmp);
                categories.dedup_by(|a, b| a.total_cmp(b).is_eq());
                categories
            })
            .collect();
        Ok(FittedColumnOneHotEncoder {
            categories,
            drop_first: self.drop_first,
            ignore_unknown: self.ignore_unknown,
        })
    }
}

/// The category tables learned by [`ColumnOneHotEncoder`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedColumnOneHotEncoder {
    categories: Vec<Vec<f64>>,
    drop_first: bool,
    ignore_unknown: bool,
}

impl FittedColumnOneHotEncoder {
    /// Returns the sorted categories of each input column.
    #[must_use]
    pub fn categories(&self) -> &[Vec<f64>] {
        &self.categories
    }

    /// Returns the number of features seen during fitting.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.categories.len()
    }

    /// Returns the number of columns [`Self::transform`] produces.
    #[must_use]
    pub fn n_output_columns(&self) -> usize {
        let dropped = usize::from(self.drop_first);
        self.categories
            .iter()
            .map(|categories| categories.len() - dropped)
            .sum()
    }

    /// Encodes every column as indicator columns.
    ///
    /// # Errors
    ///
    /// Returns an error when `records` is empty, non-finite, has a different
    /// feature count from the fitted data, or holds an unknown category while
    /// unknown categories are not ignored.
    pub fn transform(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_features(records)?;
        validate_feature_count(records.ncols(), self.n_features())?;

        let dropped = usize::from(self.drop_first);
        let mut output = Array2::zeros((records.nrows(), self.n_output_columns()));
        for (row, record) in records.rows().into_iter().enumerate() {
            let mut start = 0;
            for (column, (&value, categories)) in record.iter().zip(&self.categories).enumerate() {
                let value = normalize(value);
                match categories.binary_search_by(|category| category.total_cmp(&value)) {
                    Ok(index) if index >= dropped => output[[row, start + index - dropped]] = 1.0,
                    Ok(_) => {}
                    Err(_) if self.ignore_unknown => {}
                    Err(_) => return Err(MlError::UnknownCategory { row, column }),
                }
                start += categories.len() - dropped;
            }
        }
        Ok(output)
    }
}

/// Makes `-0.0` and `0.0` the same category.
fn normalize(value: f64) -> f64 {
    value + 0.0
}

impl<'a> Transform<ArrayView2<'a, f64>> for FittedColumnOneHotEncoder {
    type Output = Array2<f64>;

    fn transform(&self, input: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::transform(self, input)
    }
}

impl TransformerEstimator for ColumnOneHotEncoder {
    fn fit(&self, records: ArrayView2<'_, f64>) -> Result<Box<dyn FittedTransformer>> {
        Ok(Box::new(Self::fit(self, records)?))
    }
}

impl FittedTransformer for FittedColumnOneHotEncoder {
    fn transform(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Self::transform(self, records)
    }
}
