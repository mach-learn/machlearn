//! Choose a classifier's settings by log loss instead of accuracy.

use machlearn::{
    Dataset, DecisionTreeClassifier, MlError, ParameterGrid, ParameterSet, ParameterValue,
    ProbabilityEstimator, Result, ScoreDirection, StratifiedKFold, cross_validate, grid_search,
    multiclass_log_loss, probability_scorer, roc_auc_score_ovr,
};
use ndarray::{Array1, Array2};

fn build_tree(parameters: &ParameterSet) -> Result<ProbabilityEstimator<DecisionTreeClassifier>> {
    let max_depth = parameters
        .get("max_depth")
        .and_then(ParameterValue::as_u64)
        .and_then(|depth| usize::try_from(depth).ok())
        .ok_or(MlError::InvalidParameterName)?;
    Ok(ProbabilityEstimator::new(
        DecisionTreeClassifier::new().with_max_depth(Some(max_depth)),
    ))
}

fn main() -> Result<()> {
    // Two overlapping classes in one feature.
    let records = Array2::from_shape_fn((40, 1), |(row, _)| {
        let noise = u32::try_from(row * 37 % 23).unwrap_or_default();
        f64::from(noise) / 8.0 + if row % 2 == 0 { 0.0 } else { 1.5 }
    });
    let targets = Array1::from_shape_fn(40, |row| if row % 2 == 0 { "no" } else { "yes" });
    let dataset = Dataset::new(records, targets)?;
    let folds = StratifiedKFold::new(4)?.split(&dataset.targets().to_vec())?;

    let grid = ParameterGrid::default().with_parameter("max_depth", [1_u64, 2, 8])?;
    let result = grid_search(
        &grid,
        build_tree,
        &dataset,
        &folds,
        probability_scorer(multiclass_log_loss),
        ScoreDirection::Minimize,
    )?;
    for entry in result.entries() {
        println!(
            "{}. max_depth {}: log loss {:.4}",
            entry.rank(),
            entry
                .parameters()
                .get("max_depth")
                .and_then(ParameterValue::as_u64)
                .unwrap_or_default(),
            entry.mean_score()
        );
    }

    let best = build_tree(result.entries()[0].parameters())?;
    let scorer = probability_scorer(roc_auc_score_ovr);
    let areas = cross_validate(&best, &dataset, &folds, scorer)?;
    println!("ROC AUC of the best tree: {:.4}", areas.mean());
    Ok(())
}
