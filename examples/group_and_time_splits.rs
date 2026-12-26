//! Cross-validation folds for grouped rows and for rows in time order.

use machlearn::{Fold, GroupKFold, Result, TimeSeriesSplit};

fn print_folds(folds: &[Fold]) {
    for (index, fold) in folds.iter().enumerate() {
        println!("fold {}", index + 1);
        println!("  train:  {:?}", fold.train_indices());
        println!("  test:   {:?}", fold.test_indices());
        println!("  unused: {:?}", fold.unused_indices());
    }
}

fn main() -> Result<()> {
    // Several visits per patient: no patient is trained and tested on at once.
    let patients = ["ana", "ben", "ana", "cho", "ben", "dev", "ana", "cho"];
    println!("By patient:");
    print_folds(&GroupKFold::new(2)?.split(&patients)?);

    // Ten days in order: always test on later days, skipping one in between.
    println!("By time:");
    print_folds(&TimeSeriesSplit::new(3)?.with_gap(1).split(10)?);
    Ok(())
}
