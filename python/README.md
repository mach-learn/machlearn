<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo.svg" alt="MachLearn" width="340" height="64">
  </picture>
</p>

# mach_learn

Python bindings for [MachLearn](https://github.com/mach-learn/machlearn), a
machine-learning library written in Rust. It provides regression,
classification, clustering, preprocessing, and model-selection tools with a
scikit-learn-style API.

Install from PyPI as `machlearn-rs`; import it as `mach_learn`:

```bash
pip install machlearn-rs
```

## Example

```python
import numpy as np
import mach_learn

records = np.array([[0.1, 1.0], [0.2, 1.1], [5.0, 6.0], [5.2, 6.3]])
targets = np.array([0, 0, 1, 1], dtype=np.int64)

scaler = mach_learn.StandardScaler()
scaled = scaler.fit_transform(records)

model = mach_learn.LogisticRegression()
model.fit(scaled, targets)
predictions = model.predict(scaled)

print("accuracy:", mach_learn.accuracy_score(targets, predictions))
```

## Documentation

- [Project website](https://mach-learn.github.io/machlearn/)
- [Python package on PyPI](https://pypi.org/project/machlearn-rs/)
- [Rust API docs](https://docs.rs/machlearn)
- [Source code and examples](https://github.com/mach-learn/machlearn)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
