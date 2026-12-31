//! Dense symmetric eigendecomposition via the cyclic Jacobi algorithm.
//!
//! The crate has no dependencies, so the eigensolver lives here instead of
//! pulling in a linear-algebra crate. Each step applies one plane rotation
//! that zeroes a single off-diagonal entry of the matrix; for a symmetric
//! matrix the iteration converges quadratically.
//!
//! Everything here is deterministic: the rotation order is fixed and the
//! eigenvector signs are normalized, so the same matrix always yields the
//! same vectors.

use std::cmp::Ordering;

/// Result of a symmetric eigendecomposition.
pub(crate) struct Eigendecomposition {
    /// Eigenvalues in non-decreasing order.
    pub values: Vec<f64>,
    /// `vectors[i]` is the unit eigenvector belonging to `values[i]`.
    pub vectors: Vec<Vec<f64>>,
}

/// Eigendecompose a symmetric matrix `A`.
///
/// Returns the eigenvalues in non-decreasing order together with the matching
/// unit eigenvectors. `max_sweeps` bounds the number of Jacobi sweeps;
/// `tol` is the convergence threshold on the off-diagonal Frobenius norm,
/// measured relative to the largest magnitude in the matrix.
pub(crate) fn symmetric_eigendecomposition(
    matrix: &[Vec<f64>],
    max_sweeps: usize,
    tol: f64,
) -> Eigendecomposition {
    let n = matrix.len();
    if n == 0 {
        return Eigendecomposition {
            values: Vec::new(),
            vectors: Vec::new(),
        };
    }

    let mut a = matrix.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let tol = if tol > 0.0 { tol } else { 1e-12 };
    let scale = matrix
        .iter()
        .flat_map(|row| row.iter().map(|x| x.abs()))
        .fold(0.0_f64, f64::max)
        .max(1.0);

    for _ in 0..max_sweeps {
        if off_diagonal_norm(&a) <= tol * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                rotate(&mut a, &mut v, p, q);
            }
        }
    }

    // Sort the eigenvalues ascending, carrying the eigenvectors along.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i][i].partial_cmp(&a[j][j]).unwrap_or(Ordering::Equal));

    let values: Vec<f64> = order.iter().map(|&i| a[i][i]).collect();
    let vectors: Vec<Vec<f64>> = order
        .iter()
        .map(|&i| {
            let column: Vec<f64> = (0..n).map(|k| v[k][i]).collect();
            fix_sign(column)
        })
        .collect();

    Eigendecomposition { values, vectors }
}

/// Frobenius norm of the off-diagonal part of a symmetric matrix.
fn off_diagonal_norm(a: &[Vec<f64>]) -> f64 {
    let mut sum = 0.0_f64;
    for (i, row) in a.iter().enumerate() {
        for &e in row.iter().skip(i + 1) {
            sum += e * e;
        }
    }
    sum.sqrt()
}

/// One Jacobi rotation that annihilates `a[p][q]`.
fn rotate(a: &mut [Vec<f64>], v: &mut [Vec<f64>], p: usize, q: usize) {
    let n = a.len();
    let apq = a[p][q];
    if apq == 0.0 {
        return;
    }

    // t solves a[p][q] * t^2 + (a[q][q] - a[p][p]) * t - a[p][q] = 0, taking the
    // root of smaller magnitude so that |t| <= 1.
    let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
    let t = if theta >= 0.0 {
        1.0 / (theta + (1.0 + theta * theta).sqrt())
    } else {
        -1.0 / (-theta + (1.0 + theta * theta).sqrt())
    };
    if t == 0.0 {
        return;
    }
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;

    a[p][p] -= t * apq;
    a[q][q] += t * apq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;

    // Two-sided symmetric update: the pair (a[k][p], a[p][k]) is written in
    // both directions, which a row iterator cannot express without splitting
    // the borrow of `a`.
    #[allow(clippy::needless_range_loop)]
    for k in 0..n {
        if k == p || k == q {
            continue;
        }
        let akp = a[k][p];
        let akq = a[k][q];
        let nkp = c * akp - s * akq;
        let nkq = s * akp + c * akq;
        a[k][p] = nkp;
        a[p][k] = nkp;
        a[k][q] = nkq;
        a[q][k] = nkq;
    }

    for row in v.iter_mut().take(n) {
        let vkp = row[p];
        let vkq = row[q];
        row[p] = c * vkp - s * vkq;
        row[q] = s * vkp + c * vkq;
    }
}

/// Give a vector a fixed sign: its first meaningfully non-zero entry is positive.
fn fix_sign(mut vector: Vec<f64>) -> Vec<f64> {
    for x in vector.iter_mut() {
        if x.abs() > 1e-12 {
            if *x < 0.0 {
                for y in vector.iter_mut() {
                    *y = -*y;
                }
            }
            break;
        }
    }
    vector
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn test_diagonal_matrix_eigenvalues() {
        let mat = vec![vec![3.0, 0.0], vec![0.0, 1.0]];
        let eig = symmetric_eigendecomposition(&mat, 50, 1e-12);
        assert!(close(&eig.values, &[1.0, 3.0], 1e-12), "{:?}", eig.values);
        assert_eq!(eig.vectors.len(), 2);
    }

    #[test]
    fn test_symmetric_2x2() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let eig = symmetric_eigendecomposition(&mat, 50, 1e-12);
        assert!((eig.values[0] - 1.0).abs() < 1e-10, "{:?}", eig.values);
        assert!((eig.values[1] - 3.0).abs() < 1e-10, "{:?}", eig.values);
    }

    #[test]
    fn test_eigenvector_residual() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let eig = symmetric_eigendecomposition(&mat, 50, 1e-12);
        for (i, vector) in eig.vectors.iter().enumerate() {
            for (j, row) in mat.iter().enumerate() {
                let product: f64 = row.iter().zip(vector.iter()).map(|(a, b)| a * b).sum();
                // A v = lambda v holds component-wise: row j pairs with v[j].
                let expected = eig.values[i] * vector[j];
                assert!(
                    (product - expected).abs() < 1e-9,
                    "residual {}",
                    product - expected
                );
            }
        }
    }

    #[test]
    fn test_empty_matrix() {
        let eig = symmetric_eigendecomposition(&[], 10, 1e-12);
        assert!(eig.values.is_empty());
        assert!(eig.vectors.is_empty());
    }

    #[test]
    fn test_deterministic() {
        let mat = vec![
            vec![2.0, -1.0, 0.0],
            vec![-1.0, 2.0, -1.0],
            vec![0.0, -1.0, 2.0],
        ];
        let a = symmetric_eigendecomposition(&mat, 50, 1e-12);
        let b = symmetric_eigendocomposition_stub(&mat);
        assert!(close(&a.values, &b.values, 0.0));
        for (x, y) in a.vectors.iter().zip(b.vectors.iter()) {
            assert!(close(x, y, 0.0));
        }
    }

    fn symmetric_eigendocomposition_stub(mat: &[Vec<f64>]) -> Eigendecomposition {
        symmetric_eigendecomposition(mat, 50, 1e-12)
    }
}
