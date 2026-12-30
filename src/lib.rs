#![doc = include_str!("../README.md")]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg",
    html_favicon_url = "https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-mark.svg"
)]
// `MachLearn` is a project name rather than an API symbol. Requiring code
// formatting for every occurrence makes the README less natural to read.
#![allow(clippy::doc_markdown)]

pub use machlearn_core::core;
pub use machlearn_linear::discriminant_analysis;
pub use machlearn_linear::linear_model;
pub use machlearn_linear::svm;
pub use machlearn_metrics::metrics;
pub use machlearn_model_selection::inspection;
pub use machlearn_model_selection::model_selection;
pub use machlearn_preprocessing::feature_selection;
pub use machlearn_preprocessing::io;
pub use machlearn_preprocessing::preprocessing;
pub use machlearn_trees::ensemble;
pub use machlearn_trees::tree;
pub use machlearn_unsupervised::cluster;
pub use machlearn_unsupervised::decomposition;
pub use machlearn_unsupervised::naive_bayes;
pub use machlearn_unsupervised::neighbors;

pub use crate::cluster::{
    DBSCAN, FittedDBSCAN, FittedGaussianMixture, FittedKMeans, GaussianMixture, KMeans, KMeansInit,
};
pub use crate::core::{
    ClassWeight, Dataset, DatasetWithMissing, Fit, FitWeighted, MlError, Predict,
    PredictProbabilities, Result, Samples, Transform, sample_weights_by_class,
};
#[cfg(feature = "serde")]
pub use crate::core::{ENVELOPE_VERSION, ModelEnvelope};
pub use crate::decomposition::{FittedPrincipalComponentAnalysis, PrincipalComponentAnalysis};
pub use crate::discriminant_analysis::{
    FittedLinearDiscriminantAnalysis, LinearDiscriminantAnalysis,
};
pub use crate::ensemble::{
    AdaBoostClassifier, EarlyStopping, FittedAdaBoostClassifier, FittedGradientBoostingClassifier,
    FittedGradientBoostingRegressor, FittedHistGradientBoostingClassifier,
    FittedHistGradientBoostingRegressor, FittedMulticlassGradientBoostingClassifier,
    FittedRandomForestClassifier, FittedRandomForestRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    MaxFeatures, MulticlassGradientBoostingClassifier, RandomForestClassifier,
    RandomForestRegressor,
};
pub use crate::feature_selection::{
    FittedSelectKBest, FittedVarianceThreshold, SelectKBest, VarianceThreshold, f_classif,
    f_regression,
};
pub use crate::inspection::{PermutationImportance, permutation_importance};
#[cfg(feature = "arrow")]
pub use crate::io::arrays_from_record_batch;
#[cfg(feature = "csv")]
pub use crate::io::{dataset_from_csv_path, dataset_from_csv_reader};
pub use crate::linear_model::{
    ConvergenceReport, ElasticNetRegression, FittedElasticNetRegression, FittedLassoRegression,
    FittedLinearRegression, FittedLogisticRegression, FittedMulticlassLogisticRegression,
    FittedRidgeRegression, LassoRegression, LinearRegression, LogisticRegression,
    MulticlassLogisticRegression, RidgeRegression,
};
pub use crate::metrics::{
    Averaging, ClassMetrics, ClassificationMetricOptions, ClassificationReport, ConfusionMatrix,
    ZeroDivision, accuracy_score, accuracy_score_with_weights, binary_log_loss,
    binary_log_loss_with_weights, classification_report, classification_report_with_weights,
    classification_report_with_zero_division, confusion_matrix, confusion_matrix_with_weights,
    f1_score, f1_score_with_options, f1_score_with_weights, mean_absolute_error,
    mean_absolute_error_with_weights, mean_squared_error, mean_squared_error_with_weights,
    multiclass_log_loss, multiclass_log_loss_with_weights, precision_score,
    precision_score_with_options, precision_score_with_weights, r2_score, r2_score_with_weights,
    recall_score, recall_score_with_options, recall_score_with_weights, roc_auc_score,
    roc_auc_score_ovr, roc_auc_score_ovr_with_weights, roc_auc_score_with_weights,
    root_mean_squared_error, root_mean_squared_error_with_weights,
};
pub use crate::model_selection::{
    ClassProbabilities, CrossValidationScores, CurveScores, FittedProbabilityEstimator, Fold,
    GridSearchEntry, GridSearchResult, GroupKFold, KFold, ParameterGrid, ParameterSet,
    ParameterValue, ProbabilityEstimator, ScoreDirection, SplitOptions, StratifiedKFold,
    TimeSeriesSplit, cross_validate, cross_validate_with_weights, grid_search,
    grid_search_with_weights, learning_curve, probability_scorer, probability_scorer_with_weights,
    randomized_search, randomized_search_with_weights, train_test_split, validation_curve,
};
#[cfg(feature = "parallel")]
pub use crate::model_selection::{
    cross_validate_parallel, cross_validate_parallel_with_weights, grid_search_parallel,
    grid_search_parallel_with_weights, randomized_search_parallel,
    randomized_search_parallel_with_weights,
};
pub use crate::naive_bayes::{
    BernoulliNaiveBayes, FittedBernoulliNaiveBayes, FittedGaussianNaiveBayes,
    FittedMultinomialNaiveBayes, GaussianNaiveBayes, MultinomialNaiveBayes,
};
pub use crate::neighbors::{
    FittedKNeighborsClassifier, FittedKNeighborsRegressor, KNeighborsClassifier,
    KNeighborsRegressor, Weighting,
};
pub use crate::preprocessing::{
    ColumnOneHotEncoder, ColumnTransformer, FittedColumnOneHotEncoder, FittedColumnTransformer,
    FittedLabelEncoder, FittedMinMaxScaler, FittedOneHotEncoder, FittedPipeline,
    FittedPipelineEstimator, FittedPolynomialFeatures, FittedSimpleImputer, FittedStandardScaler,
    FittedTransformer, ImputationStrategy, LabelEncoder, MinMaxScaler, OneHotEncoder, Pipeline,
    PipelineEstimator, PolynomialFeatures, Remainder, SimpleImputer, StandardScaler,
    TransformerEstimator,
};
pub use crate::svm::{
    FittedSupportVectorClassifier, FittedSupportVectorRegressor, Gamma, Kernel,
    SupportVectorClassifier, SupportVectorRegressor,
};
pub use crate::tree::{
    DecisionTreeClassifier, DecisionTreeRegressor, FittedDecisionTreeClassifier,
    FittedDecisionTreeRegressor,
};
