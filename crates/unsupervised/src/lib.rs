//! Clustering, dimensionality reduction, naive Bayes, and neighbor-based
//! estimators.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg"
)]

/// Clustering estimators.
pub mod cluster;
/// Dimensionality-reduction estimators.
pub mod decomposition;
/// Probabilistic classifiers.
pub mod naive_bayes;
/// Distance-based estimators for classification and regression.
pub mod neighbors;
