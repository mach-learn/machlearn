use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::error::{require_fitted, to_py_err};
use crate::options::parse_kmeans_init;

/// K-means clustering.
#[pyclass(name = "KMeans")]
pub struct PyKMeans {
    config: machlearn::KMeans,
    fitted: Option<machlearn::FittedKMeans>,
}

#[pymethods]
impl PyKMeans {
    #[new]
    #[pyo3(signature = (n_clusters, *, init="k-means++", max_iterations=300, tolerance=1e-4, seed=42))]
    fn new(
        n_clusters: usize,
        init: &str,
        max_iterations: usize,
        tolerance: f64,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::KMeans::new(n_clusters)
                .map_err(to_py_err)?
                .with_init(parse_kmeans_init(init)?)
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?
                .with_seed(seed),
            fitted: None,
        })
    }

    /// Fits cluster centroids to `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts the nearest cluster index for each row of `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let labels = fitted.predict(records.as_array()).map_err(to_py_err)?;
        let labels: ndarray::Array1<i64> = labels.mapv(|value| value as i64);
        Ok(labels.into_pyarray(py))
    }

    /// Returns one centroid row per cluster.
    #[getter]
    fn centroids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading centroids")?;
        Ok(fitted.centroids().clone().into_pyarray(py))
    }

    /// Returns the sum of squared distances from every training row to its
    /// assigned centroid.
    #[getter]
    fn inertia(&self) -> PyResult<f64> {
        Ok(require_fitted(&self.fitted, "reading inertia")?.inertia())
    }

    /// Returns the number of iterations completed.
    #[getter]
    fn n_iterations(&self) -> PyResult<usize> {
        Ok(require_fitted(&self.fitted, "reading n_iterations")?.iterations())
    }

    /// Returns whether the centroids settled within `tolerance` before
    /// `max_iterations` ran out.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(require_fitted(&self.fitted, "reading converged")?.converged())
    }
}

/// Density-based spatial clustering (DBSCAN).
///
/// Unlike `KMeans`, DBSCAN has no `predict` for new points: it only labels
/// the rows it was fitted on (see `labels`). Noise points (reachable from no
/// core point) are encoded as `-1`, matching the common convention.
#[pyclass(name = "DBSCAN")]
pub struct PyDBSCAN {
    config: machlearn::DBSCAN,
    fitted: Option<machlearn::FittedDBSCAN>,
}

#[pymethods]
impl PyDBSCAN {
    #[new]
    fn new(eps: f64, min_samples: usize) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::DBSCAN::new(eps, min_samples).map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits DBSCAN to `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Returns one label per training row, in training order; `-1` marks
    /// noise.
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading labels"))?;
        let labels: ndarray::Array1<i64> = fitted
            .labels()
            .mapv(|label| label.map_or(-1, |cluster| cluster as i64));
        Ok(labels.into_pyarray(py))
    }

    /// Returns the number of clusters discovered (not counting noise).
    fn n_clusters(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading n_clusters"))?;
        Ok(fitted.n_clusters())
    }
}

/// Gaussian mixture model clustering (expectation-maximization).
#[pyclass(name = "GaussianMixture")]
pub struct PyGaussianMixture {
    config: machlearn::GaussianMixture,
    fitted: Option<machlearn::FittedGaussianMixture>,
}

#[pymethods]
impl PyGaussianMixture {
    #[new]
    #[pyo3(signature = (n_components, *, max_iterations=100, tolerance=1e-3, reg_covar=1e-6, seed=42))]
    fn new(
        n_components: usize,
        max_iterations: usize,
        tolerance: f64,
        reg_covar: f64,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::GaussianMixture::new(n_components)
                .map_err(to_py_err)?
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?
                .with_reg_covar(reg_covar)
                .map_err(to_py_err)?
                .with_seed(seed),
            fitted: None,
        })
    }

    /// Fits the mixture to `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts the most likely component index for each row of `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let labels = fitted.predict(records.as_array()).map_err(to_py_err)?;
        let labels: ndarray::Array1<i64> = labels.mapv(|value| value as i64);
        Ok(labels.into_pyarray(py))
    }

    /// Predicts one membership-probability column per component.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict_proba()"))?;
        let probabilities = fitted
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the mixing weight of each component.
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading weights")?;
        Ok(fitted.weights().clone().into_pyarray(py))
    }

    /// Returns one mean row per component.
    #[getter]
    fn means<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading means")?;
        Ok(fitted.means().clone().into_pyarray(py))
    }

    /// Returns the full covariance matrix of each component, with shape
    /// `(n_components, n_features, n_features)`.
    #[getter]
    fn covariances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading covariances")?;
        let matrices: Vec<_> = fitted
            .covariances()
            .iter()
            .map(|matrix| matrix.view())
            .collect();
        let covariances = ndarray::stack(ndarray::Axis(0), &matrices)
            .expect("a fitted mixture has equally sized covariance matrices");
        Ok(covariances.into_pyarray(py))
    }

    /// Returns the average log-likelihood of a training row.
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(require_fitted(&self.fitted, "reading log_likelihood")?.log_likelihood())
    }

    /// Returns the number of iterations completed.
    #[getter]
    fn n_iterations(&self) -> PyResult<usize> {
        Ok(require_fitted(&self.fitted, "reading n_iterations")?.n_iterations())
    }

    /// Returns whether the log-likelihood settled within `tolerance` before
    /// `max_iterations` ran out.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(require_fitted(&self.fitted, "reading converged")?.converged())
    }
}
