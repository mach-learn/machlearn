//! Maps every feature to a small number of ordered bins.

// ndarray views are lightweight descriptors and are passed by value.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{ArrayView1, ArrayView2};

/// The bin of every training value, stored column by column.
pub(super) struct BinnedFeatures {
    /// Upper bounds of each feature's bins, without the last bin's. A value
    /// belongs to the first bin whose bound is at least as large.
    pub(super) thresholds: Vec<Vec<f64>>,
    pub(super) columns: Vec<Vec<u8>>,
}

impl BinnedFeatures {
    /// Learns at most `max_bins` bins per feature from `records`, in which
    /// `NaN` marks a missing value.
    pub(super) fn new(records: ArrayView2<'_, f64>, max_bins: usize) -> Self {
        let thresholds: Vec<Vec<f64>> = records
            .columns()
            .into_iter()
            .map(|column| thresholds(column, max_bins))
            .collect();
        let columns = records
            .columns()
            .into_iter()
            .zip(&thresholds)
            .map(|(column, thresholds)| {
                column
                    .iter()
                    .map(|&value| bin_of(thresholds, value))
                    .collect()
            })
            .collect();
        Self {
            thresholds,
            columns,
        }
    }

    /// Number of bins holding observed values of `feature`. Missing values
    /// have the bin with this index.
    pub(super) fn value_bins(&self, feature: usize) -> usize {
        self.thresholds[feature].len() + 1
    }
}

fn bin_of(thresholds: &[f64], value: f64) -> u8 {
    let bin = if value.is_nan() {
        thresholds.len() + 1
    } else {
        thresholds.partition_point(|&threshold| threshold < value)
    };
    // There are at most 255 value bins, so the missing bin is at most 255.
    u8::try_from(bin).unwrap_or(u8::MAX)
}

/// A boundary that sends `lower` left and `upper` right, halfway between them
/// when that is representable.
fn midpoint(lower: f64, upper: f64) -> f64 {
    let middle = lower / 2.0 + upper / 2.0;
    if middle >= lower && middle < upper {
        middle
    } else {
        lower
    }
}

/// Splits one feature between every pair of distinct values when there are at
/// most `max_bins` of them, and at evenly spaced quantiles otherwise.
fn thresholds(column: ArrayView1<'_, f64>, max_bins: usize) -> Vec<f64> {
    let mut values: Vec<f64> = column.iter().copied().filter(|v| !v.is_nan()).collect();
    values.sort_unstable_by(f64::total_cmp);
    let mut distinct = values.clone();
    distinct.dedup();
    if distinct.len() <= max_bins {
        return distinct
            .windows(2)
            .map(|pair| midpoint(pair[0], pair[1]))
            .collect();
    }

    let mut thresholds: Vec<f64> = (1..max_bins)
        .map(|quantile| {
            // The inverse of the empirical distribution function, averaging
            // the two neighbors where it jumps.
            let scaled = quantile * values.len();
            let position = scaled / max_bins;
            if scaled % max_bins == 0 {
                midpoint(values[position - 1], values[position])
            } else {
                values[position]
            }
        })
        .collect();
    thresholds.dedup();
    // Nothing lies above the largest value, so a bound there separates nothing.
    let largest = values[values.len() - 1];
    thresholds.retain(|&threshold| threshold < largest);
    thresholds
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};

    use super::BinnedFeatures;

    #[test]
    fn few_distinct_values_get_a_bin_each_and_missing_values_their_own() {
        let records = array![[3.0], [1.0], [f64::NAN], [1.0], [2.0]];

        let binned = BinnedFeatures::new(records.view(), 255);

        assert_eq!(binned.thresholds, [vec![1.5, 2.5]]);
        assert_eq!(binned.columns, [vec![2, 0, 3, 0, 1]]);
        assert_eq!(binned.value_bins(0), 3);
    }

    #[test]
    fn many_distinct_values_are_binned_by_quantile() {
        let records =
            Array2::from_shape_fn((1000, 1), |(row, _)| f64::from(u16::try_from(row).unwrap()));

        let binned = BinnedFeatures::new(records.view(), 4);

        assert_eq!(binned.thresholds, [vec![249.5, 499.5, 749.5]]);
    }

    #[test]
    fn neighboring_floats_stay_apart() {
        let records = array![[1.0], [1.0 + f64::EPSILON]];

        let binned = BinnedFeatures::new(records.view(), 2);

        assert_eq!(binned.columns, [vec![0, 1]]);
    }
}
