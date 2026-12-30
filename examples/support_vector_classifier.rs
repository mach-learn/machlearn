//! Classifying points that no straight line can separate.

use machlearn::{Dataset, Kernel, Result, SupportVectorClassifier};
use ndarray::array;

fn main() -> Result<()> {
    // The classes sit on opposite diagonals, as in an exclusive or.
    let records = array![
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        [1.0, -1.0],
        [-0.8, -0.9],
        [0.9, -0.8]
    ];
    let targets = array!["same", "same", "mixed", "mixed", "same", "mixed"];
    let dataset = Dataset::new(records, targets)?;
    let queries = array![[0.7, 0.8], [-0.7, 0.8]];

    for (name, kernel) in [("linear", Kernel::Linear), ("rbf", Kernel::default())] {
        let model = SupportVectorClassifier::new()
            .with_c(10.0)?
            .with_kernel(kernel)
            .fit(&dataset)?;
        println!("{name}: {:?}", model.predict(queries.view())?);
        println!("  support vectors: {}", model.support_indices().len());
    }
    Ok(())
}
