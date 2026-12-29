use machlearn::MlError;
use ndarray::{Array2, ArrayView2, Axis, Slice};
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::error::to_py_err;

/// One transformer and the columns it receives.
type Selection = (Vec<usize>, Py<PyAny>);

/// Different transformers applied to different columns.
///
/// `transformers` is a list of `(columns, transformer)` pairs, where `columns`
/// is a list of zero-based column indices and `transformer` has
/// `fit_transform(records)` and `transform(records)`. Each pair needs its own
/// transformer object.
///
/// The output holds the columns of every transformer, in the order given,
/// followed by the unselected columns when `remainder` is `"passthrough"`.
/// With the default, `"drop"`, unselected columns are left out.
#[pyclass(name = "ColumnTransformer")]
pub struct PyColumnTransformer {
    transformers: Vec<Selection>,
    passthrough: bool,
    /// The fitted feature count and the columns passed through.
    fitted: Option<(usize, Vec<usize>)>,
}

impl PyColumnTransformer {
    fn remainder_columns(&self, feature_count: usize) -> PyResult<Vec<usize>> {
        let mut selected = vec![false; feature_count];
        for &column in self.transformers.iter().flat_map(|(columns, _)| columns) {
            *selected.get_mut(column).ok_or_else(|| {
                to_py_err(MlError::ColumnOutOfRange {
                    column,
                    feature_count,
                })
            })? = true;
        }
        Ok((0..feature_count)
            .filter(|&column| self.passthrough && !selected[column])
            .collect())
    }

    /// Calls `method` on every transformer with its columns and joins the
    /// results with the passed-through columns.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        records: ArrayView2<'_, f64>,
        remainder: &[usize],
        method: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut blocks = Vec::with_capacity(self.transformers.len() + 1);
        for (columns, transformer) in &self.transformers {
            let selected = records.select(Axis(1), columns).to_pyarray(py);
            let output = transformer.bind(py).call_method1(method, (selected,))?;
            let block = output
                .cast::<PyArray2<f64>>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "{method}() of a column transformer step must return a 2-D float array"
                    ))
                })?
                .readonly()
                .as_array()
                .to_owned();
            if block.nrows() != records.nrows() {
                return Err(to_py_err(MlError::MismatchedTransformedRows {
                    expected: records.nrows(),
                    actual: block.nrows(),
                }));
            }
            blocks.push(block);
        }

        let passed = records.select(Axis(1), remainder);
        if let Some(((row, column), _)) =
            passed.indexed_iter().find(|(_, value)| value.is_infinite())
        {
            return Err(to_py_err(MlError::InfiniteFeature {
                row,
                column: remainder[column],
            }));
        }
        blocks.push(passed);

        let width = blocks.iter().map(Array2::ncols).sum();
        let mut joined = Array2::zeros((records.nrows(), width));
        let mut start = 0;
        for block in blocks {
            let end = start + block.ncols();
            joined
                .slice_axis_mut(Axis(1), Slice::from(start..end))
                .assign(&block);
            start = end;
        }
        Ok(joined.to_pyarray(py))
    }

    fn fit_apply<'py>(
        &mut self,
        py: Python<'py>,
        records: ArrayView2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        // A failure part of the way through leaves some transformers refitted.
        self.fitted = None;
        machlearn::core::validate_feature_shape(records).map_err(to_py_err)?;
        let remainder = self.remainder_columns(records.ncols())?;
        if self.transformers.is_empty() && remainder.is_empty() {
            return Err(to_py_err(MlError::EmptyFeatures));
        }
        let output = self.apply(py, records, &remainder, "fit_transform")?;
        self.fitted = Some((records.ncols(), remainder));
        Ok(output)
    }
}

#[pymethods]
impl PyColumnTransformer {
    #[new]
    #[pyo3(signature = (transformers, remainder="drop"))]
    fn new(
        py: Python<'_>,
        transformers: Vec<(Vec<usize>, Bound<'_, PyAny>)>,
        remainder: &str,
    ) -> PyResult<Self> {
        let passthrough = match remainder {
            "drop" => false,
            "passthrough" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "remainder must be \"drop\" or \"passthrough\"; received \"{other}\""
                )));
            }
        };
        let mut steps: Vec<Selection> = Vec::with_capacity(transformers.len());
        for (columns, transformer) in transformers {
            if columns.is_empty() {
                return Err(to_py_err(MlError::EmptyColumnSelection));
            }
            for method in ["fit_transform", "transform"] {
                if !transformer.hasattr(method)? {
                    return Err(PyTypeError::new_err(format!(
                        "every column transformer step must have a {method}() method; received {}",
                        transformer.repr()?
                    )));
                }
            }
            // Fitting one object twice would replace what it learned first.
            if steps
                .iter()
                .any(|(_, other)| other.bind(py).is(&transformer))
            {
                return Err(PyValueError::new_err(
                    "each (columns, transformer) pair needs its own transformer object",
                ));
            }
            steps.push((columns, transformer.unbind()));
        }
        Ok(Self {
            transformers: steps,
            passthrough,
            fitted: None,
        })
    }

    /// Fits every transformer to its own columns of `records`.
    fn fit(&mut self, py: Python<'_>, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fit_apply(py, records.as_array())?;
        Ok(())
    }

    /// Transforms each selected group of columns and joins the results.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (feature_count, remainder) = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before transform()"))?;
        let records = records.as_array();
        machlearn::core::validate_feature_shape(records).map_err(to_py_err)?;
        machlearn::core::validate_feature_count(records.ncols(), *feature_count)
            .map_err(to_py_err)?;
        self.apply(py, records, remainder, "transform")
    }

    /// Fits to `records`, then returns them transformed.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.fit_apply(py, records.as_array())
    }

    /// Returns the `(columns, transformer)` pairs, in order.
    #[getter]
    fn transformers(&self, py: Python<'_>) -> Vec<Selection> {
        self.transformers
            .iter()
            .map(|(columns, transformer)| (columns.clone(), transformer.clone_ref(py)))
            .collect()
    }

    /// Returns `"drop"` or `"passthrough"`.
    #[getter]
    fn remainder(&self) -> &'static str {
        if self.passthrough {
            "passthrough"
        } else {
            "drop"
        }
    }
}
