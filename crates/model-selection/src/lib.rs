//! Dataset splitting, cross-validation, and model-agnostic inspection tools.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg"
)]

/// Model-agnostic tools for inspecting a fitted estimator's behavior.
pub mod inspection;
/// Dataset splitting and, later, model-selection utilities.
pub mod model_selection;
