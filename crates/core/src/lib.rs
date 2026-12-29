//! Fundamental data structures, traits, and the internal numerical solver
//! shared by every `MachLearn` estimator crate.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg"
)]

/// Fundamental data structures and traits.
pub mod core;
/// Internal numerical solver backend (least-squares, ridge).
pub mod solver;
