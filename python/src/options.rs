//! Parsers for options that Python passes as strings or numbers.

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

/// The number of features tried at each split, as Python passes it.
#[derive(FromPyObject)]
pub enum MaxFeatures {
    #[pyo3(annotation = "int")]
    Count(usize),
    #[pyo3(annotation = "str")]
    Rule(String),
}

/// Parses a forest's `max_features` argument: `None` for every feature,
/// `"sqrt"`, `"log2"`, or a fixed count.
pub fn parse_max_features(max_features: Option<MaxFeatures>) -> PyResult<machlearn::MaxFeatures> {
    match max_features {
        None => Ok(machlearn::MaxFeatures::All),
        Some(MaxFeatures::Count(count)) => Ok(machlearn::MaxFeatures::Fixed(count)),
        Some(MaxFeatures::Rule(rule)) => match rule.as_str() {
            "sqrt" => Ok(machlearn::MaxFeatures::Sqrt),
            "log2" => Ok(machlearn::MaxFeatures::Log2),
            other => Err(PyValueError::new_err(format!(
                "max_features must be None, \"sqrt\", \"log2\", or a positive integer; \
                 received {other:?}"
            ))),
        },
    }
}

/// Parses the `weights` argument of the nearest-neighbor estimators.
pub fn parse_weighting(weights: &str) -> PyResult<machlearn::Weighting> {
    match weights {
        "uniform" => Ok(machlearn::Weighting::Uniform),
        "distance" => Ok(machlearn::Weighting::Distance),
        other => Err(PyValueError::new_err(format!(
            "weights must be \"uniform\" or \"distance\"; received {other:?}"
        ))),
    }
}

/// Parses the `init` argument of `KMeans`.
pub fn parse_kmeans_init(init: &str) -> PyResult<machlearn::KMeansInit> {
    match init {
        "k-means++" => Ok(machlearn::KMeansInit::PlusPlus),
        "random" => Ok(machlearn::KMeansInit::Random),
        other => Err(PyValueError::new_err(format!(
            "init must be \"k-means++\" or \"random\"; received {other:?}"
        ))),
    }
}

/// Parses the `average` argument of precision, recall, and F1.
pub fn parse_averaging(average: &str) -> PyResult<machlearn::Averaging> {
    match average {
        "macro" => Ok(machlearn::Averaging::Macro),
        "weighted" => Ok(machlearn::Averaging::Weighted),
        "micro" => Ok(machlearn::Averaging::Micro),
        other => Err(PyValueError::new_err(format!(
            "average must be \"macro\", \"weighted\", or \"micro\"; received {other:?}"
        ))),
    }
}

/// What a metric returns when it has nothing to divide by, as Python passes
/// it.
#[derive(FromPyObject)]
pub enum ZeroDivision {
    #[pyo3(annotation = "int")]
    Value(i64),
    #[pyo3(annotation = "str")]
    Action(String),
}

/// Parses a `zero_division` argument: `0`, `1`, or `"error"`.
pub fn parse_zero_division(zero_division: &ZeroDivision) -> PyResult<machlearn::ZeroDivision> {
    let received = match zero_division {
        ZeroDivision::Value(0) => return Ok(machlearn::ZeroDivision::Zero),
        ZeroDivision::Value(1) => return Ok(machlearn::ZeroDivision::One),
        ZeroDivision::Action(action) if action == "error" => {
            return Ok(machlearn::ZeroDivision::Error);
        }
        ZeroDivision::Value(value) => value.to_string(),
        ZeroDivision::Action(action) => format!("{action:?}"),
    };
    Err(PyValueError::new_err(format!(
        "zero_division must be 0, 1, or \"error\"; received {received}"
    )))
}
