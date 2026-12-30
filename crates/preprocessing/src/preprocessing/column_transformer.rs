// `ArrayView2` is a lightweight view descriptor; accepting it by value avoids
// requiring callers to borrow a temporary view.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array2, ArrayView2, Axis, Slice};

use super::{FittedTransformer, TransformerEstimator};
use machlearn_core::core::{
    MlError, Result, Transform, validate_feature_count, validate_feature_shape,
};

/// What a [`ColumnTransformer`] does with columns that no transformer selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Remainder {
    /// Leaves the unselected columns out of the output.
    #[default]
    Drop,
    /// Appends the unselected columns, unchanged and in their original order.
    ///
    /// Missing values (`NaN`) are kept, so that a later step can fill them in.
    /// Infinite values are rejected.
    Passthrough,
}

/// Applies different transformers to different feature columns.
///
/// Each transformer sees only the columns selected for it. The output holds
/// the columns of every transformer, in the order they were added, followed by
/// the unselected columns when the remainder is [`Remainder::Passthrough`].
/// A column may be selected by more than one transformer.
///
/// It is itself a [`TransformerEstimator`], so it can be a [`Pipeline`] step.
///
/// ```
/// use machlearn_preprocessing::preprocessing::{
///     ColumnTransformer, MinMaxScaler, Remainder, StandardScaler,
/// };
/// use ndarray::array;
///
/// let records = array![[1.0, 7.0, 10.0], [3.0, 8.0, 30.0]];
/// let fitted = ColumnTransformer::new()
///     .with_columns([0], StandardScaler::default())
///     .with_columns([2], MinMaxScaler::default())
///     .with_remainder(Remainder::Passthrough)
///     .fit(records.view())?;
///
/// assert_eq!(
///     fitted.transform(records.view())?,
///     array![[-1.0, 0.0, 7.0], [1.0, 1.0, 8.0]]
/// );
/// # Ok::<(), machlearn_core::core::MlError>(())
/// ```
///
/// [`Pipeline`]: super::Pipeline
#[derive(Default)]
pub struct ColumnTransformer {
    transformers: Vec<(Vec<usize>, Box<dyn TransformerEstimator>)>,
    remainder: Remainder,
}

impl ColumnTransformer {
    /// Creates a column transformer with no transformers, which drops every
    /// column until one is added.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            transformers: Vec::new(),
            remainder: Remainder::Drop,
        }
    }

    /// Adds a transformer for the zero-based `columns`, which it receives in
    /// the given order.
    #[must_use]
    pub fn with_columns<Estimator>(
        mut self,
        columns: impl IntoIterator<Item = usize>,
        estimator: Estimator,
    ) -> Self
    where
        Estimator: TransformerEstimator + 'static,
    {
        self.transformers
            .push((columns.into_iter().collect(), Box::new(estimator)));
        self
    }

    /// Sets what happens to columns that no transformer selects.
    #[must_use]
    pub const fn with_remainder(mut self, remainder: Remainder) -> Self {
        self.remainder = remainder;
        self
    }

    /// Returns the number of configured transformers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.transformers.len()
    }

    /// Returns whether no transformer has been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transformers.is_empty()
    }

    /// Fits every transformer to its own columns of `records`.
    ///
    /// # Errors
    ///
    /// Returns an error when `records` has no rows or columns, a column
    /// selection is empty or out of range, the output would have no columns,
    /// or any transformer fails to fit.
    pub fn fit(&self, records: ArrayView2<'_, f64>) -> Result<FittedColumnTransformer> {
        validate_feature_shape(records)?;
        let feature_count = records.ncols();
        let mut selected = vec![false; feature_count];
        for (columns, _) in &self.transformers {
            if columns.is_empty() {
                return Err(MlError::EmptyColumnSelection);
            }
            for &column in columns {
                *selected.get_mut(column).ok_or(MlError::ColumnOutOfRange {
                    column,
                    feature_count,
                })? = true;
            }
        }
        let remainder: Vec<usize> = match self.remainder {
            Remainder::Drop => Vec::new(),
            Remainder::Passthrough => (0..feature_count)
                .filter(|&column| !selected[column])
                .collect(),
        };
        if self.transformers.is_empty() && remainder.is_empty() {
            return Err(MlError::EmptyFeatures);
        }

        let transformers = self
            .transformers
            .iter()
            .map(|(columns, estimator)| {
                let fitted = estimator
                    .fit(records.select(Axis(1), columns).view())
                    .map_err(|error| in_input_columns(error, columns))?;
                Ok((columns.clone(), fitted))
            })
            .collect::<Result<_>>()?;

        Ok(FittedColumnTransformer {
            transformers,
            remainder,
            feature_count,
        })
    }
}

/// The learned state of a [`ColumnTransformer`].
pub struct FittedColumnTransformer {
    transformers: Vec<(Vec<usize>, Box<dyn FittedTransformer>)>,
    remainder: Vec<usize>,
    feature_count: usize,
}

impl FittedColumnTransformer {
    /// Returns the number of fitted transformers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.transformers.len()
    }

    /// Returns whether there are no fitted transformers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transformers.is_empty()
    }

    /// Returns the number of features seen during fitting.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.feature_count
    }

    /// Returns the columns passed through unchanged, in output order.
    #[must_use]
    pub fn remainder_columns(&self) -> &[usize] {
        &self.remainder
    }

    /// Transforms each selected group of columns and joins the results.
    ///
    /// # Errors
    ///
    /// Returns an error when `records` is empty or has a different feature
    /// count from the fitted data, a passed-through value is infinite, or any
    /// transformer fails or changes the number of rows.
    pub fn transform(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_feature_shape(records)?;
        validate_feature_count(records.ncols(), self.feature_count)?;

        let mut blocks = Vec::with_capacity(self.transformers.len() + 1);
        for (columns, transformer) in &self.transformers {
            let block = transformer
                .transform(records.select(Axis(1), columns).view())
                .map_err(|error| in_input_columns(error, columns))?;
            if block.nrows() != records.nrows() {
                return Err(MlError::MismatchedTransformedRows {
                    expected: records.nrows(),
                    actual: block.nrows(),
                });
            }
            blocks.push(block);
        }

        let passed = records.select(Axis(1), &self.remainder);
        if let Some(((row, column), _)) =
            passed.indexed_iter().find(|(_, value)| value.is_infinite())
        {
            return Err(MlError::InfiniteFeature {
                row,
                column: self.remainder[column],
            });
        }
        blocks.push(passed);

        let width = blocks.iter().map(Array2::ncols).sum();
        let mut output = Array2::zeros((records.nrows(), width));
        let mut start = 0;
        for block in blocks {
            let end = start + block.ncols();
            output
                .slice_axis_mut(Axis(1), Slice::from(start..end))
                .assign(&block);
            start = end;
        }
        Ok(output)
    }
}

/// Rewrites a column index relative to a selection into the index of that
/// column in the whole input.
fn in_input_columns(mut error: MlError, columns: &[usize]) -> MlError {
    if let MlError::NonFiniteFeature { column, .. }
    | MlError::InfiniteFeature { column, .. }
    | MlError::NegativeFeature { column, .. }
    | MlError::UnknownCategory { column, .. }
    | MlError::AllValuesMissing { column }
    | MlError::NonFiniteImputationStatistic { column } = &mut error
    {
        *column = columns.get(*column).copied().unwrap_or(*column);
    }
    error
}

impl<'a> Transform<ArrayView2<'a, f64>> for FittedColumnTransformer {
    type Output = Array2<f64>;

    fn transform(&self, input: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::transform(self, input)
    }
}

impl TransformerEstimator for ColumnTransformer {
    fn fit(&self, records: ArrayView2<'_, f64>) -> Result<Box<dyn FittedTransformer>> {
        Ok(Box::new(Self::fit(self, records)?))
    }
}

impl FittedTransformer for FittedColumnTransformer {
    fn transform(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Self::transform(self, records)
    }
}
