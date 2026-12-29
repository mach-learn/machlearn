<p><img src="https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo.svg" alt="MachLearn" width="340" height="64"></p>

# machlearn-rs

Classical machine learning for NumPy arrays, implemented in Rust. These are
the Python bindings for [MachLearn](https://github.com/mach-learn/machlearn).

> **Warning:** this is an early release. APIs may change between versions, and
> it is not recommended for production use.

It includes linear models, decision trees, random forests, boosting, nearest
neighbors, naive Bayes, clustering, PCA, preprocessing, pipelines, metrics,
cross-validation, and hyperparameter search.

## Install

```bash
pip install machlearn-rs
```

The package is imported as `mach_learn`.

Requires Python 3.9 or later. Building from source also needs a Rust toolchain
(1.85 or later).

## Example

```python
import numpy as np
import mach_learn

records = np.array([[0.1, 1.0], [0.2, 1.1], [5.0, 6.0], [5.2, 6.3]])
targets = np.array([0, 0, 1, 1], dtype=np.int64)

scaled = mach_learn.StandardScaler().fit_transform(records)

model = mach_learn.LogisticRegression()
model.fit(scaled, targets)
print("accuracy:", mach_learn.accuracy_score(targets, model.predict(scaled)))
```

See the [bindings guide](https://github.com/mach-learn/machlearn/blob/main/python/README.md)
for the full list of classes and more examples, and the
[changelog](https://github.com/mach-learn/machlearn/blob/main/python/CHANGELOG.md)
for what is new in each version.

## License

MIT or Apache-2.0, at your option.
