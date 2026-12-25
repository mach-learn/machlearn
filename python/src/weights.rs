use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Parses scikit-learn's `class_weight` argument: `None` or `"balanced"`.
pub fn parse_class_weight(class_weight: Option<&str>) -> PyResult<machlearn::ClassWeight> {
    match class_weight {
        None => Ok(machlearn::ClassWeight::Uniform),
        Some("balanced") => Ok(machlearn::ClassWeight::Balanced),
        Some(other) => Err(PyValueError::new_err(format!(
            "class_weight must be None or \"balanced\"; received {other:?}"
        ))),
    }
}
