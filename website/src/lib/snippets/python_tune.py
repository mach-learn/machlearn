def ridge(alpha):
    return ml.Pipeline([ml.StandardScaler()], ml.RidgeRegression(alpha))

result = ml.grid_search(
    ridge,
    {"alpha": [0.01, 0.1, 1.0, 10.0]},
    records,
    targets,
    ml.KFold(5, shuffle=True, seed=7),
    ml.r2_score,
    maximize=True,
)
print("best:", result.best.params, result.best.mean_score)
