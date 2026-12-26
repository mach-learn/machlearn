use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::core::Result;

/// Fits an estimator to features and targets.
///
/// Implementations should keep configuration in the estimator and return an
/// immutable fitted model. This makes it impossible to call prediction APIs on
/// a model that has not been fitted.
pub trait Fit<X, Y> {
    /// Model produced by fitting the estimator.
    type Fitted;

    /// Fits the estimator to `features` and `targets`.
    ///
    /// # Errors
    ///
    /// Returns an error when the inputs are incompatible with the estimator or
    /// fitting cannot produce a valid model.
    fn fit(&self, features: X, targets: Y) -> Result<Self::Fitted>;
}

/// Fits an estimator while letting some training rows count more than others.
///
/// Implement this next to [`Fit`] to use an estimator with weighted
/// cross-validation and hyperparameter search. A row with a weight of zero
/// should be treated as if it were absent.
pub trait FitWeighted<X, Y>: Fit<X, Y> {
    /// Fits the estimator to `features` and `targets`, with one weight per row.
    ///
    /// # Errors
    ///
    /// Returns an error when [`Fit::fit`] would, or when the weights do not
    /// match the rows or are not usable.
    fn fit_weighted(
        &self,
        features: X,
        targets: Y,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted>;
}

/// Generates predictions from a fitted model.
pub trait Predict<X> {
    /// Prediction container produced by the model.
    type Output;

    /// Predicts outputs for `features`.
    ///
    /// # Errors
    ///
    /// Returns an error when the features are incompatible with the fitted
    /// model or prediction cannot produce a valid output.
    fn predict(&self, features: X) -> Result<Self::Output>;
}

/// Predicts class probabilities from a fitted classifier.
///
/// Implement this next to [`Predict`] to score a custom classifier by its
/// probabilities in cross-validation and hyperparameter search.
pub trait PredictProbabilities {
    /// The type of the class labels.
    type Label;

    /// Returns the classes in sorted order.
    fn classes(&self) -> &[Self::Label];

    /// Predicts one row per record and one column per class, in the order of
    /// [`Self::classes`].
    ///
    /// # Errors
    ///
    /// Returns an error when the records are incompatible with the fitted
    /// model or prediction cannot produce valid probabilities.
    fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>>;
}

impl<Model: PredictProbabilities> PredictProbabilities for &Model {
    type Label = Model::Label;

    fn classes(&self) -> &[Self::Label] {
        (**self).classes()
    }

    fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        (**self).predict_probabilities(records)
    }
}

/// Transforms input data using fitted preprocessing state.
pub trait Transform<X> {
    /// Container produced by the transformation.
    type Output;

    /// Applies the fitted transformation to `input`.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is incompatible with the fitted
    /// transformer or transformation cannot produce a valid output.
    fn transform(&self, input: X) -> Result<Self::Output>;
}
