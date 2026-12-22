//! Arithmetic functions.

use core::ops::{Bound, RangeBounds};

#[inline]
pub fn div_rem(num: usize, divisor: usize) -> (usize, usize) {
    (num / divisor, num % divisor)
}

#[inline]
pub fn round_up_to_next(unrounded: usize, target_alignment: usize) -> usize {
    assert!(target_alignment.is_power_of_two());
    (unrounded + target_alignment - 1) & !(target_alignment - 1)
}

/// Converts a range of rows to the range of the blocks that hold these rows.
///
/// A row can take more than one block, so an included end has to cover all the blocks of its row,
/// and an excluded start has to skip all of them.
#[inline]
pub fn blocks_of_rows<R: RangeBounds<usize>>(
    rows: R,
    row_size: usize,
) -> (Bound<usize>, Bound<usize>) {
    let next = |row: usize| row.checked_add(1).expect("row index overflow");
    let start = match rows.start_bound() {
        Bound::Included(&row) => Bound::Included(row * row_size),
        Bound::Excluded(&row) => Bound::Included(next(row) * row_size),
        Bound::Unbounded => Bound::Unbounded,
    };
    let end = match rows.end_bound() {
        Bound::Included(&row) => Bound::Excluded(next(row) * row_size),
        Bound::Excluded(&row) => Bound::Excluded(row * row_size),
        Bound::Unbounded => Bound::Unbounded,
    };
    (start, end)
}

/// A value for borrowing through the `Index` trait.
pub static TRUE: bool = true;
/// A value for borrowing through the `Index` trait.
pub static FALSE: bool = false;
