//! Data preparation: scaling, imputation, encoding, feature selection, and
//! dataset I/O.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg"
)]

/// Removing uninformative feature columns before fitting a model.
pub mod feature_selection;
/// Optional dataset input/output helpers.
pub mod io;
/// Data scaling and, later, feature-transformation utilities.
pub mod preprocessing;
