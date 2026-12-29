use std::ops::Bound;

use bit_matrix::BitMatrix;

#[test]
fn test_submatrix() {
    let mut matrix = <BitMatrix>::new(5, 4);
    let points = &[
        (0, 0),
        (0, 1),
        (0, 3),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
        (3, 1),
        (3, 3),
        (4, 3),
    ];
    for &(i, j) in points {
        matrix.set(i, j, true);
    }
    let submatrix = matrix.sub_matrix(1..=3);
    let mut iter = submatrix.iter();
    assert!(iter.next().unwrap().get(0));
    assert!(!iter.next().unwrap().get(2));
    assert_eq!(iter.next().unwrap().small_slice_aligned(1, 3), 0b101);
}

#[test]
fn test_submatrix_ranges() {
    // A row of 70 bits takes 3 blocks of 32 bits.
    for cols in [4, 32, 70] {
        let mut matrix = <BitMatrix>::new(5, cols);
        for row in 0..5 {
            matrix.set(row, row % cols, true);
            matrix.set(row, cols - 1, true);
        }
        let rows = |start, end| -> Vec<Vec<bool>> {
            (start..end)
                .map(|row| matrix.iter_row(row).collect())
                .collect()
        };
        let ranges = [
            ((Bound::Included(1), Bound::Excluded(3)), 1, 3),
            ((Bound::Included(1), Bound::Included(3)), 1, 4),
            ((Bound::Included(0), Bound::Included(4)), 0, 5),
            ((Bound::Excluded(1), Bound::Excluded(4)), 2, 4),
            ((Bound::Excluded(1), Bound::Included(4)), 2, 5),
            ((Bound::Unbounded, Bound::Included(0)), 0, 1),
            ((Bound::Excluded(3), Bound::Unbounded), 4, 5),
            ((Bound::Excluded(4), Bound::Unbounded), 5, 5),
        ];
        for (range, start, end) in ranges {
            let expected = rows(start, end);

            let sub_matrix = matrix.sub_matrix(range);
            let actual: Vec<Vec<bool>> = sub_matrix
                .iter()
                .map(|row| row.iter_bits(cols).collect())
                .collect();
            assert_eq!(actual, expected, "sub_matrix({range:?}), {cols} columns");

            let mut copy = matrix.clone();
            let mut sub_matrix = copy.sub_matrix_mut(range);
            let actual: Vec<Vec<bool>> = sub_matrix
                .iter_mut()
                .map(|row| row.iter_bits(cols).collect())
                .collect();
            assert_eq!(
                actual, expected,
                "sub_matrix_mut({range:?}), {cols} columns"
            );

            let mut copy = matrix.clone();
            let whole = copy.sub_matrix_mut(..);
            let sub_matrix = whole.sub_matrix(range);
            let actual: Vec<Vec<bool>> = sub_matrix
                .iter()
                .map(|row| row.iter_bits(cols).collect())
                .collect();
            assert_eq!(
                actual, expected,
                "sub_matrix({range:?}) of a sub-matrix, {cols} columns"
            );
        }
    }
}

#[test]
#[should_panic(expected = "cell index overflow")]
fn test_submatrix_row_overflow() {
    let matrix: BitMatrix = BitMatrix::new(4, 70);
    let _ = matrix.sub_matrix(usize::MAX / 3 + 1..);
}
