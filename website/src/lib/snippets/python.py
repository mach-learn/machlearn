import numpy as np
import machlearn

dataset = machlearn.Dataset(
    np.array([[1.0], [2.0], [3.0], [4.0]]),
    np.array([10.0, 20.0, 30.0, 40.0]),
)
train, test = machlearn.train_test_split(dataset, 0.25, seed=7)

model = machlearn.LinearRegression()
model.fit(train)
print(model.predict(test.records))
