//! Graph Laplacian matrix construction.
//!
//! Provides combinatorial and normalized Laplacian matrices,
//! and computes the Laplacian eigenvalue spectrum.

use crate::{dot, jacobi, mat_vec, Graph};

/// Build the combinatorial Laplacian matrix `L = D - A`.
///
/// `D` is the degree matrix and `A` is the adjacency matrix.
pub fn combinatorial_laplacian(graph: &Graph) -> Vec<Vec<f64>> {
    let n = graph.vertex_count();
    let adj = graph.adjacency_matrix();
    let mut lap = vec![vec![0.0; n]; n];
    for i in 0..n {
        let deg: f64 = adj[i].iter().sum();
        lap[i][i] = deg;
        for j in 0..n {
            if i != j {
                lap[i][j] = -adj[i][j];
            }
        }
    }
    lap
}

/// Build the symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`.
pub fn normalized_laplacian(graph: &Graph) -> Vec<Vec<f64>> {
    let n = graph.vertex_count();
    let adj = graph.adjacency_matrix();
    let mut lap = vec![vec![0.0; n]; n];

    let degrees: Vec<f64> = (0..n).map(|i| adj[i].iter().sum()).collect();

    for i in 0..n {
        lap[i][i] = 1.0;
        for j in 0..n {
            if i != j && adj[i][j] > 0.0 {
                let d_sqrt_i = degrees[i].sqrt().max(1e-15);
                let d_sqrt_j = degrees[j].sqrt().max(1e-15);
                lap[i][j] = -adj[i][j] / (d_sqrt_i * d_sqrt_j);
            }
        }
    }
    lap
}

/// Build the random-walk normalized Laplacian `L_rw = I - D^{-1} A`.
pub fn random_walk_laplacian(graph: &Graph) -> Vec<Vec<f64>> {
    let n = graph.vertex_count();
    let adj = graph.adjacency_matrix();
    let mut lap = vec![vec![0.0; n]; n];

    for i in 0..n {
        let deg: f64 = adj[i].iter().sum();
        lap[i][i] = 1.0;
        if deg > 1e-15 {
            for j in 0..n {
                if i != j {
                    lap[i][j] = -adj[i][j] / deg;
                }
            }
        }
    }
    lap
}

/// Compute the eigenvalues of the combinatorial Laplacian.
///
/// Returns the `n` eigenvalues in non-decreasing order. The spectrum comes
/// from a dense symmetric eigendecomposition (the Jacobi algorithm in
/// `src/jacobi.rs`), so these are the actual eigenvalues of `L = D - A`,
/// not an approximation of one.
///
/// Eigenvalues whose magnitude is below `tol * scale` — `scale` being the
/// largest magnitude in the spectrum — are reported as exactly `0.0`, which
/// removes round-off noise around the zero eigenvalues carried by the
/// connected components.
///
/// `max_iter` bounds the number of Jacobi sweeps. One sweep is a full
/// `O(n^3)` pass, so the budget is clamped to `8..=100`: the iteration
/// converges within a handful of sweeps, and the lower bound keeps the
/// answer accurate even when a caller asks for very few iterations.
///
/// For a directed graph the combinatorial Laplacian is not symmetric and can
/// have complex eigenvalues, so the helper eigendecomposes the symmetrized
/// matrix `(L + L^T) / 2` instead.
pub fn laplacian_eigenvalues(graph: &Graph, max_iter: usize, tol: f64) -> Vec<f64> {
    laplacian_eigendecomposition(graph, max_iter, tol).0
}

/// Internal: eigenvalues and eigenvectors of the (symmetrized) combinatorial
/// Laplacian.
///
/// The eigenvalues are non-decreasing and `vectors[i]` is the unit
/// eigenvector belonging to `values[i]`.
pub(crate) fn laplacian_eigendecomposition(
    graph: &Graph,
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = graph.vertex_count();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut lap = combinatorial_laplacian(graph);
    symmetrize(&mut lap);

    let sweeps = max_iter.clamp(8, 100);
    let eig = jacobi::symmetric_eigendecomposition(&lap, sweeps, tol);

    let scale = eig
        .values
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        .max(1.0);
    let zero_tol = tol.max(1e-12) * scale;

    let values = eig
        .values
        .into_iter()
        .map(|v| if v.abs() <= zero_tol { 0.0 } else { v })
        .collect();

    (values, eig.vectors)
}

/// Symmetrize a square matrix in place: `(A + A^T) / 2`.
// The average of a mirrored pair reads `mat[i][j]` and `mat[j][i]` and
// writes both, which a row iterator cannot express without splitting the
// borrow of `mat`.
#[allow(clippy::needless_range_loop)]
fn symmetrize(mat: &mut [Vec<f64>]) {
    let n = mat.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[i][j] + mat[j][i]);
            mat[i][j] = avg;
            mat[j][i] = avg;
        }
    }
}

/// Compute the trace of the Laplacian (equals 2m where m = number of edges for simple graphs).
pub fn laplacian_trace(graph: &Graph) -> f64 {
    let lap = combinatorial_laplacian(graph);
    (0..graph.vertex_count()).map(|i| lap[i][i]).sum()
}

/// Compute the quadratic form `x^T L x` for a vector `x`.
pub fn quadratic_form(graph: &Graph, x: &[f64]) -> f64 {
    let lap = combinatorial_laplacian(graph);
    let lx = mat_vec(&lap, x);
    dot(x, &lx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Graph;

    #[test]
    fn test_combinatorial_laplacian_path() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let lap = combinatorial_laplacian(&g);
        assert!((lap[0][0] - 1.0).abs() < 1e-10);
        assert!((lap[1][1] - 2.0).abs() < 1e-10);
        assert!((lap[2][2] - 1.0).abs() < 1e-10);
        assert!((lap[0][1] - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_laplacian_row_sum_zero() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let lap = combinatorial_laplacian(&g);
        for (i, row) in lap.iter().enumerate() {
            let row_sum: f64 = row.iter().sum();
            assert!(row_sum.abs() < 1e-10, "Row {} sum = {}", i, row_sum);
        }
    }

    #[test]
    fn test_normalized_laplacian_diagonal() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let lap = normalized_laplacian(&g);
        for (i, row) in lap.iter().enumerate() {
            assert!((row[i] - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_random_walk_laplacian() {
        let mut g = Graph::new(2);
        g.add_edge(0, 1, 1.0);
        let lap = random_walk_laplacian(&g);
        assert!((lap[0][0] - 1.0).abs() < 1e-10);
        assert!((lap[0][1] - (-1.0)).abs() < 1e-10);
        assert!((lap[1][0] - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_laplacian_trace() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let t = laplacian_trace(&g);
        // trace = 2 * edge_count for simple graph
        assert!((t - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_form() {
        let mut g = Graph::new(2);
        g.add_edge(0, 1, 1.0);
        let x = vec![1.0, -1.0];
        let q = quadratic_form(&g, &x);
        // x^T L x = (x0 - x1)^2 = 4
        assert!((q - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_laplacian_eigenvalues_path3_exact() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
        // P3 eigenvalues: 0, 1, 3
        assert_eq!(eigs.len(), 3);
        assert!((eigs[0] - 0.0).abs() < 1e-9, "{:?}", eigs);
        assert!((eigs[1] - 1.0).abs() < 1e-9, "{:?}", eigs);
        assert!((eigs[2] - 3.0).abs() < 1e-9, "{:?}", eigs);
    }

    #[test]
    fn test_laplacian_eigenvalues_path_closed_form() {
        // The Laplacian spectrum of the path P_n is 2 - 2 cos(k pi / n).
        for n in 2..=8 {
            let mut g = Graph::new(n);
            for i in 0..(n - 1) {
                g.add_edge(i, i + 1, 1.0);
            }
            let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
            assert_eq!(eigs.len(), n);
            for (k, &eig) in eigs.iter().enumerate() {
                let expected = 2.0 - 2.0 * ((k as f64) * std::f64::consts::PI / (n as f64)).cos();
                assert!(
                    (eig - expected).abs() < 1e-9,
                    "P{} eigenvalue {}: {} vs {}",
                    n,
                    k,
                    eig,
                    expected
                );
            }
        }
    }

    #[test]
    fn test_laplacian_eigenvalues_complete_graph() {
        // K_n has the spectrum {0, n (with multiplicity n-1)}.
        for n in 2..=6 {
            let mut g = Graph::new(n);
            for i in 0..n {
                for j in (i + 1)..n {
                    g.add_edge(i, j, 1.0);
                }
            }
            let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
            assert_eq!(eigs.len(), n);
            assert!((eigs[0] - 0.0).abs() < 1e-9, "{:?}", eigs);
            for k in 1..n {
                assert!((eigs[k] - n as f64).abs() < 1e-9, "{:?}", eigs);
            }
        }
    }

    #[test]
    fn test_laplacian_eigenvalues_cycle_closed_form() {
        // The Laplacian spectrum of the cycle C_n is 2 - 2 cos(2 pi k / n).
        for n in 3..=10 {
            let mut g = Graph::new(n);
            for i in 0..n {
                g.add_edge(i, (i + 1) % n, 1.0);
            }
            let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
            assert_eq!(eigs.len(), n);
            // The closed form is not ascending in k for a cycle, so compare
            // the sorted spectrum against the sorted closed form.
            let mut expected: Vec<f64> = (0..n)
                .map(|k| 2.0 - 2.0 * ((2.0 * (k as f64)) * std::f64::consts::PI / (n as f64)).cos())
                .collect();
            expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for (k, (&eig, &exp)) in eigs.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (eig - exp).abs() < 1e-9,
                    "C{} eigenvalue {}: {} vs {}",
                    n,
                    k,
                    eig,
                    exp
                );
            }
        }
    }

    #[test]
    fn test_laplacian_eigenvalues_sum_equals_trace() {
        let mut g = Graph::new(5);
        for i in 0..5 {
            g.add_edge(i, (i + 1) % 5, 1.0);
        }
        let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
        let sum: f64 = eigs.iter().sum();
        assert!((sum - laplacian_trace(&g)).abs() < 1e-9, "{:?}", eigs);
    }

    #[test]
    fn test_laplacian_eigenvalues_disconnected_second_is_zero() {
        // Two disjoint edges: the Laplacian has two zero eigenvalues.
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(2, 3, 1.0);
        let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
        assert_eq!(eigs.len(), 4);
        assert_eq!(eigs[0], 0.0);
        assert_eq!(eigs[1], 0.0, "{:?}", eigs);
        assert!((eigs[2] - 2.0).abs() < 1e-9, "{:?}", eigs);
    }

    #[test]
    fn test_laplacian_eigenvalues_connected_second_is_positive() {
        let mut g = Graph::new(4);
        for i in 0..4 {
            g.add_edge(i, (i + 1) % 4, 1.0);
        }
        let eigs = laplacian_eigenvalues(&g, 500, 1e-12);
        assert!(eigs[0].abs() < 1e-9, "{:?}", eigs);
        assert!(eigs[1] > 0.0, "{:?}", eigs);
    }

    #[test]
    fn test_laplacian_eigenvalues_deterministic() {
        let mut g = Graph::new(6);
        for i in 0..6 {
            g.add_edge(i, (i + 1) % 6, 1.0);
        }
        let a = laplacian_eigenvalues(&g, 500, 1e-12);
        let b = laplacian_eigenvalues(&g, 500, 1e-12);
        assert_eq!(a, b);
    }

    #[test]
    fn test_empty_graph_laplacian() {
        let g = Graph::new(0);
        let lap = combinatorial_laplacian(&g);
        assert!(lap.is_empty());
    }
}
