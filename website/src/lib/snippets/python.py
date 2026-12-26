import numpy as np
import mach_learn as ml

rng = np.random.default_rng(0)
records = rng.normal(size=(120, 3))
targets = records @ np.array([2.0, -1.0, 0.0]) + rng.normal(scale=0.3, size=120)

train, test = ml.train_test_split(ml.Dataset(records, targets), 0.25, seed=7)

model = ml.LinearRegression()
model.fit(train)
print("R2:", ml.r2_score(test.targets, model.predict(test.records)))
