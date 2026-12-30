use thiserror::Error;

/// Errors returned by `MachLearn` operations.
#[derive(Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum MlError {
    /// A dataset has no rows.
    #[error("a dataset must contain at least one sample")]
    EmptySamples,

    /// A dataset has no feature columns.
    #[error("a dataset must contain at least one feature")]
    EmptyFeatures,

    /// A target or label collection has no entries.
    #[error("at least one target label is required")]
    EmptyTargets,

    /// Feature and target arrays contain different sample counts.
    #[error("feature rows ({feature_rows}) do not match target count ({target_count})")]
    MismatchedSampleCount {
        /// Number of rows in the feature matrix.
        feature_rows: usize,
        /// Number of entries in the target vector.
        target_count: usize,
    },

    /// An input has a different feature count from the fitted model.
    #[error("expected {expected} features, but received {actual}")]
    MismatchedFeatureCount {
        /// Feature count learned during fitting.
        expected: usize,
        /// Feature count supplied to the operation.
        actual: usize,
    },

    /// A feature contains NaN or infinity.
    #[error("feature at row {row}, column {column} is not finite")]
    NonFiniteFeature {
        /// Zero-based row containing the value.
        row: usize,
        /// Zero-based column containing the value.
        column: usize,
    },

    /// A feature contains positive or negative infinity.
    #[error("feature at row {row}, column {column} is infinite")]
    InfiniteFeature {
        /// Zero-based row containing the value.
        row: usize,
        /// Zero-based column containing the value.
        column: usize,
    },

    /// A fraction lies outside its supported interval.
    #[error("test fraction must be finite and strictly between 0 and 1; received {0}")]
    InvalidTestFraction(f64),

    /// A requested output range is empty, reversed, or non-finite.
    #[error(
        "feature range must contain finite values with minimum below maximum; received ({minimum}, {maximum})"
    )]
    InvalidFeatureRange {
        /// Requested lower bound.
        minimum: f64,
        /// Requested upper bound.
        maximum: f64,
    },

    /// A fitted label encoder did not observe a label during fitting.
    #[error("label at position {index} was not observed during fitting")]
    UnknownLabel {
        /// Position of the unknown label in the supplied input.
        index: usize,
    },

    /// An encoded class index lies outside the fitted class table.
    #[error(
        "encoded label at position {position} has class index {class_index}, but only {class_count} classes exist"
    )]
    InvalidClassIndex {
        /// Position of the invalid encoded label.
        position: usize,
        /// Invalid class index supplied by the caller.
        class_index: usize,
        /// Number of classes learned during fitting.
        class_count: usize,
    },

    /// A column contains no observed values from which to learn a statistic.
    #[error("feature column {column} contains only missing values")]
    AllValuesMissing {
        /// Zero-based feature column.
        column: usize,
    },

    /// A constant imputation value is NaN or infinite.
    #[error("imputation constant must be finite; received {0}")]
    InvalidImputationConstant(f64),

    /// Computing an imputation statistic produced a non-finite value.
    #[error("imputation statistic for feature column {column} is not finite")]
    NonFiniteImputationStatistic {
        /// Zero-based feature column.
        column: usize,
    },

    /// A metric was requested with no observations.
    #[error("a metric requires at least one observation")]
    EmptyMetricInput,

    /// Actual and predicted value collections have different lengths.
    #[error("actual value count ({actual}) does not match prediction count ({predicted})")]
    MismatchedMetricInput {
        /// Number of actual target values.
        actual: usize,
        /// Number of predicted values.
        predicted: usize,
    },

    /// An actual target supplied to a metric is NaN or infinite.
    #[error("actual target at position {index} is not finite")]
    NonFiniteActualTarget {
        /// Position of the non-finite target.
        index: usize,
    },

    /// A prediction supplied to a metric is NaN or infinite.
    #[error("prediction at position {index} is not finite")]
    NonFinitePrediction {
        /// Position of the non-finite prediction.
        index: usize,
    },

    /// R-squared is undefined because every actual target is identical.
    #[error("R-squared is undefined when all actual targets are constant")]
    ConstantTargets,

    /// A metric computation overflowed or otherwise produced a non-finite result.
    #[error("metric {metric} produced a non-finite result")]
    NonFiniteMetricResult {
        /// Name of the metric that failed.
        metric: &'static str,
    },

    /// A per-class classification metric has a zero denominator.
    #[error("metric {metric} is undefined for class index {class_index}")]
    UndefinedClassificationMetric {
        /// Name of the undefined metric.
        metric: &'static str,
        /// Index in the sorted class list.
        class_index: usize,
    },

    /// A probability is NaN or infinite.
    #[error("probability at position {index} is not finite")]
    NonFiniteProbability {
        /// Position of the invalid probability.
        index: usize,
    },

    /// A probability lies outside the inclusive interval from zero to one.
    #[error("probability at position {index} must be between 0 and 1; received {value}")]
    InvalidProbability {
        /// Position of the invalid probability.
        index: usize,
        /// Invalid probability value.
        value: f64,
    },

    /// A binary metric received a target collection with the wrong class count.
    #[error("a binary metric requires exactly two observed classes; received {class_count}")]
    ExpectedBinaryTargets {
        /// Number of distinct observed target classes.
        class_count: usize,
    },

    /// A multiclass estimator received fewer than three target classes.
    #[error(
        "a multiclass estimator requires at least three observed classes; received {class_count}"
    )]
    ExpectedMulticlassTargets {
        /// Number of distinct observed target classes.
        class_count: usize,
    },

    /// The requested positive label does not occur in the actual targets.
    #[error("the requested positive label was not found in the actual targets")]
    PositiveLabelNotFound,

    /// An operation requires more observations than were supplied.
    #[error("at least {required} samples are required, but only {actual} were supplied")]
    InsufficientSamples {
        /// Minimum supported sample count.
        required: usize,
        /// Actual sample count.
        actual: usize,
    },

    /// A cross-validation configuration requests fewer than two folds.
    #[error("cross-validation requires at least two folds; received {n_splits}")]
    InvalidFoldCount {
        /// Invalid number of requested folds.
        n_splits: usize,
    },

    /// A group-aware cross-validation has fewer distinct groups than folds.
    #[error("at least {required} distinct groups are required, but only {actual} were supplied")]
    InsufficientGroups {
        /// Minimum number of distinct groups.
        required: usize,
        /// Actual number of distinct groups.
        actual: usize,
    },

    /// A fixed training or test size for cross-validation folds is zero.
    #[error("the training and test sizes of a fold must be at least one; received {0}")]
    InvalidFoldSize(usize),

    /// A cross-validation fold is not a complete, disjoint dataset partition.
    #[error("cross-validation fold {fold_index} is not a valid dataset partition")]
    InvalidFoldPartition {
        /// Zero-based position of the invalid fold.
        fold_index: usize,
    },

    /// A cross-validation scorer returned NaN or infinity.
    #[error("cross-validation scorer returned a non-finite value for fold {fold_index}")]
    NonFiniteCrossValidationScore {
        /// Zero-based position of the affected fold.
        fold_index: usize,
    },

    /// A parameter name is empty or contains only whitespace.
    #[error("parameter names must not be empty or contain only whitespace")]
    InvalidParameterName,

    /// A parameter name occurs more than once in a grid.
    #[error("parameter '{name}' already exists in the grid")]
    DuplicateParameter {
        /// Repeated parameter name.
        name: String,
    },

    /// A grid parameter has no candidate values.
    #[error("parameter '{name}' must contain at least one candidate value")]
    EmptyParameterValues {
        /// Parameter without candidates.
        name: String,
    },

    /// A floating-point parameter candidate is NaN or infinity.
    #[error("floating-point candidate {value_index} for parameter '{name}' is not finite")]
    NonFiniteParameterValue {
        /// Parameter containing the invalid candidate.
        name: String,
        /// Zero-based position of the invalid candidate.
        value_index: usize,
    },

    /// A parameter grid has too many combinations to represent.
    #[error("parameter grid is too large to expand")]
    ParameterGridTooLarge,

    /// A linear-model design matrix does not have full column rank.
    #[error(
        "design matrix has numerical rank {rank}, but {feature_count} independent columns are required"
    )]
    RankDeficientDesign {
        /// Estimated numerical matrix rank.
        rank: usize,
        /// Number of design-matrix columns.
        feature_count: usize,
    },

    /// A numerical solver produced NaN or infinity.
    #[error("linear solver produced a non-finite coefficient at position {index}")]
    NonFiniteSolverOutput {
        /// Position of the invalid coefficient.
        index: usize,
    },

    /// A regularization strength is negative, NaN, or infinite.
    #[error("regularization strength must be finite and non-negative; received {0}")]
    InvalidRegularization(f64),

    /// An iterative optimizer exhausted its iteration budget.
    #[error("optimization did not converge after {iterations} iterations")]
    OptimizationDidNotConverge {
        /// Number of iterations completed before stopping.
        iterations: usize,
    },

    /// A maximum iteration budget is zero.
    #[error("maximum iterations must be at least one; received {0}")]
    InvalidMaxIterations(usize),

    /// A convergence tolerance is non-positive, NaN, or infinite.
    #[error("convergence tolerance must be finite and positive; received {0}")]
    InvalidTolerance(f64),

    /// A requested neighbor count is zero.
    #[error("the number of neighbors must be at least one; received {0}")]
    InvalidNeighborCount(usize),

    /// A variance-smoothing term is negative, NaN, or infinite.
    #[error("variance smoothing must be finite and non-negative; received {0}")]
    InvalidVarianceSmoothing(f64),

    /// A minimum split sample count is less than two.
    #[error("minimum samples to split must be at least two; received {0}")]
    InvalidMinSamplesSplit(usize),

    /// A minimum leaf sample count is zero.
    #[error("minimum samples per leaf must be at least one; received {0}")]
    InvalidMinSamplesLeaf(usize),

    /// A random-forest estimator count is zero.
    #[error("the number of estimators must be at least one; received {0}")]
    InvalidEstimatorCount(usize),

    /// A fixed maximum feature count is zero.
    #[error("a fixed maximum feature count must be at least one; received {0}")]
    InvalidMaxFeatures(usize),

    /// A requested cluster count is zero.
    #[error("the number of clusters must be at least one; received {0}")]
    InvalidClusterCount(usize),

    /// A requested principal-component count is zero.
    #[error("the number of components must be at least one; received {0}")]
    InvalidComponentCount(usize),

    /// A requested principal-component count exceeds what the training data
    /// supports.
    #[error(
        "at most {maximum} components are available for this data, but {requested} were requested"
    )]
    TooManyComponents {
        /// Number of components requested.
        requested: usize,
        /// Largest supported component count for the training data.
        maximum: usize,
    },

    /// A deserialized `ModelEnvelope` (available under the `serde` feature)
    /// reports a format version this crate version does not support.
    #[error(
        "model envelope version {found} is not supported; this version of MachLearn supports version {supported}"
    )]
    UnsupportedEnvelopeVersion {
        /// Version recorded in the deserialized envelope.
        found: u32,
        /// Envelope version this crate version supports.
        supported: u32,
    },

    /// Encoding or decoding a model with `bincode` failed (available under
    /// the `bincode` feature).
    #[error("bincode (de)serialization failed: {0}")]
    SerializationError(String),

    /// Reading or writing a serialized model file failed (available under
    /// the `bincode` feature).
    #[error("model file I/O failed: {0}")]
    IoError(String),

    /// Reading or parsing a CSV data source failed.
    #[error("failed to read CSV data: {0}")]
    CsvError(String),

    /// Reading or converting Arrow data failed.
    #[error("failed to read Arrow data: {0}")]
    ArrowError(String),

    /// An Elastic Net mixing ratio lies outside the closed interval `[0, 1]`.
    #[error("l1_ratio must be finite and between 0 and 1 inclusive; received {0}")]
    InvalidL1Ratio(f64),

    /// A boosting learning rate is non-positive, NaN, or infinite.
    #[error("learning_rate must be finite and positive; received {0}")]
    InvalidLearningRate(f64),

    /// The first weak learner in an `AdaBoost` ensemble performed no better
    /// than random guessing, so no ensemble could be built.
    #[error(
        "the first weak learner performed no better than random guessing; an AdaBoost ensemble could not be fit"
    )]
    WeakLearnerNoBetterThanRandom,

    /// A permutation-importance repeat count is zero.
    #[error("the number of repeats must be at least one; received {0}")]
    InvalidRepeatCount(usize),

    /// A feature required to be non-negative (such as a word count) is
    /// negative.
    #[error("feature at row {row}, column {column} must be non-negative")]
    NegativeFeature {
        /// Zero-based row containing the value.
        row: usize,
        /// Zero-based column containing the value.
        column: usize,
    },

    /// A Naive Bayes additive-smoothing factor is negative, NaN, or
    /// infinite.
    #[error("alpha must be finite and non-negative; received {0}")]
    InvalidAlpha(f64),

    /// A DBSCAN neighborhood radius is non-positive, NaN, or infinite.
    #[error("eps must be finite and positive; received {0}")]
    InvalidEps(f64),

    /// A DBSCAN minimum neighborhood size is zero.
    #[error("min_samples must be at least one; received {0}")]
    InvalidMinSamples(usize),

    /// A polynomial feature expansion degree is zero.
    #[error("degree must be at least one; received {0}")]
    InvalidDegree(usize),

    /// A univariate ANOVA F-test requires at least two observed classes.
    #[error("at least {required} classes are required, but only {actual} were observed")]
    InsufficientClasses {
        /// Minimum supported class count.
        required: usize,
        /// Actual observed class count.
        actual: usize,
    },

    /// A variance-threshold filter's minimum variance is negative, NaN, or
    /// infinite.
    #[error("threshold must be finite and non-negative; received {0}")]
    InvalidVarianceThreshold(f64),

    /// A probability matrix's column count does not match the supplied
    /// class list.
    #[error("expected {expected} classes, but probabilities have {actual} columns")]
    MismatchedClassCount {
        /// Number of classes supplied.
        expected: usize,
        /// Number of probability columns supplied.
        actual: usize,
    },

    /// A randomized-search iteration count is zero.
    #[error("n_iter must be at least one; received {0}")]
    InvalidSearchIterations(usize),

    /// A learning-curve or validation-curve call supplied no points to
    /// evaluate.
    #[error("at least one point (training size or parameter value) is required")]
    EmptyCurvePoints,

    /// The number of sample weights differs from the number of rows.
    #[error("expected {expected} sample weights, but received {actual}")]
    MismatchedSampleWeightCount {
        /// Number of rows.
        expected: usize,
        /// Number of weights supplied.
        actual: usize,
    },

    /// A sample weight is negative, NaN, or infinite.
    #[error("sample weight at index {index} must be finite and non-negative; received {value}")]
    InvalidSampleWeight {
        /// Index of the invalid weight.
        index: usize,
        /// The invalid weight.
        value: f64,
    },

    /// Sample weights sum to zero or overflow.
    #[error("sample weights must have a positive, finite sum; received {0}")]
    InvalidTotalSampleWeight(f64),

    /// A histogram bin limit is outside what one byte can index.
    #[error("max_bins must be between 2 and 255; received {0}")]
    InvalidMaxBins(usize),

    /// A tree leaf limit is too small to allow a split.
    #[error("maximum leaf nodes must be at least two; received {0}")]
    InvalidMaxLeafNodes(usize),

    /// An early-stopping validation fraction lies outside its interval.
    #[error("validation fraction must be finite and strictly between 0 and 1; received {0}")]
    InvalidValidationFraction(f64),

    /// An early-stopping patience is zero.
    #[error("the number of iterations without change must be at least one; received {0}")]
    InvalidPatience(usize),

    /// A support vector penalty is non-positive, NaN, or infinite.
    #[error("C must be finite and positive; received {0}")]
    InvalidPenalty(f64),

    /// A support vector regression band is negative, NaN, or infinite.
    #[error("epsilon must be finite and non-negative; received {0}")]
    InvalidEpsilon(f64),

    /// A kernel width coefficient is non-positive, NaN, or infinite.
    #[error("gamma must be finite and positive; received {0}")]
    InvalidGamma(f64),

    /// A kernel constant term is NaN or infinite.
    #[error("coef0 must be finite; received {0}")]
    InvalidKernelCoefficient(f64),

    /// A kernel overflowed for two training rows.
    #[error("the kernel of rows {first_row} and {second_row} is not finite")]
    NonFiniteKernel {
        /// Zero-based first training row.
        first_row: usize,
        /// Zero-based second training row.
        second_row: usize,
    },

    /// A one-hot encoder met a category it did not see during fitting.
    #[error("category at row {row}, column {column} was not observed during fitting")]
    UnknownCategory {
        /// Zero-based row containing the value.
        row: usize,
        /// Zero-based column containing the value.
        column: usize,
    },

    /// A column transformer was given a transformer with no columns.
    #[error("a column selection must contain at least one column")]
    EmptyColumnSelection,

    /// A selected column does not exist in the input.
    #[error("column {column} is out of range for {feature_count} features")]
    ColumnOutOfRange {
        /// Zero-based selected column.
        column: usize,
        /// Number of columns in the input.
        feature_count: usize,
    },

    /// A transformer returned a different number of rows from its input.
    #[error("a transformer returned {actual} rows for {expected} input rows")]
    MismatchedTransformedRows {
        /// Number of input rows.
        expected: usize,
        /// Number of rows returned.
        actual: usize,
    },
}

/// Result type returned by `MachLearn` operations.
pub type Result<T> = std::result::Result<T, MlError>;
