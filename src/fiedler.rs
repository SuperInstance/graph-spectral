//! Fiedler vector and algebraic connectivity.
//!
//! Provides computation of the Fiedler vector (eigenvector corresponding
//! to the second-smallest Laplacian eigenvalue) and algebraic connectivity.

use crate::{laplacian, normalize, Graph};

/// Result of Fiedler vector computation.
#[derive(Debug, Clone)]
pub struct FiedlerResult {
    /// Algebraic connectivity (second-smallest Laplacian eigenvalue).
    pub algebraic_connectivity: f64,
    /// Fiedler vector (eigenvector for the second-smallest eigenvalue).
    pub fiedler_vector: Vec<f64>,
}

/// Compute the Fiedler vector and algebraic connectivity.
///
/// The Fiedler vector is the eigenvector corresponding to the second-smallest
/// eigenvalue of the graph Laplacian, and `algebraic_connectivity` is that
/// eigenvalue, also written `λ₂`. Both come from a dense symmetric
/// eigendecomposition of the combinatorial Laplacian, so they are the genuine
/// `λ₂` and its eigenvector rather than a power-iteration estimate of the
/// largest remaining eigenvalue.
///
/// For a disconnected graph `λ₂` is `0.0` and the returned vector is the
/// second null vector of the Laplacian, which is orthogonal to the constant
/// vector.
///
/// `max_iter` bounds the number of Jacobi sweeps (clamped to `8..=100`);
/// `tol` is the convergence threshold on the off-diagonal norm.
pub fn fiedler(graph: &Graph, max_iter: usize, tol: f64) -> FiedlerResult {
    let n = graph.vertex_count();
    if n <= 1 {
        return FiedlerResult {
            algebraic_connectivity: 0.0,
            fiedler_vector: vec![0.0; n],
        };
    }

    let (values, vectors) = laplacian::laplacian_eigendecomposition(graph, max_iter, tol);
    let algebraic_connectivity = values[1].max(0.0);
    let mut fiedler_vector = vectors[1].clone();
    normalize(&mut fiedler_vector);

    FiedlerResult {
        algebraic_connectivity,
        fiedler_vector,
    }
}

/// Internal: the unit Fiedler vector, shared by the clustering and Cheeger
/// sweeps so that all of them see the same `λ₂` eigenvector.
pub(crate) fn fiedler_vector_for(graph: &Graph, max_iter: usize, tol: f64) -> Vec<f64> {
    fiedler(graph, max_iter, tol).fiedler_vector
}

/// Compute only the algebraic connectivity (second-smallest Laplacian eigenvalue).
pub fn algebraic_connectivity(graph: &Graph, max_iter: usize, tol: f64) -> f64 {
    fiedler(graph, max_iter, tol).algebraic_connectivity
}

/// Compute the Fiedler vector normalized to unit length.
pub fn normalized_fiedler(graph: &Graph, max_iter: usize, tol: f64) -> Vec<f64> {
    let result = fiedler(graph, max_iter, tol);
    result.fiedler_vector
}

/// Check if a graph is connected using the Fiedler value.
///
/// A graph is connected if and only if the algebraic connectivity is positive.
/// Eigenvalues below the numerical zero threshold of the spectrum are
/// reported as `0.0`, so a graph whose `λ₂` falls below that threshold is
/// reported as disconnected.
pub fn is_connected(graph: &Graph) -> bool {
    algebraic_connectivity(graph, 500, 1e-8) > 0.0
}

/// Compute the number of zero eigenvalues of the Laplacian (= number of connected components).
///
/// An eigenvalue counts as zero when its magnitude is at most `tol`
/// relative to the largest magnitude in the spectrum, which is the same
/// numerical zero threshold the spectrum helper uses.
pub fn connected_component_count(graph: &Graph, max_iter: usize, tol: f64) -> usize {
    let eigs = laplacian::laplacian_eigenvalues(graph, max_iter, tol);
    let scale = eigs
        .iter()
        .fold(0.0_f64, |acc, e| acc.max(e.abs()))
        .max(1.0);
    let threshold = tol.max(1e-12) * scale;
    eigs.iter()
        .filter(|&&e| e.abs() <= threshold)
        .count()
        .max(1)
}

/// Compute the spectral gap of the Laplacian: the difference between the
/// two smallest Laplacian eigenvalues, `λ₂ - λ₁`.
///
/// For a connected graph `λ₁ = 0`, so the gap is the algebraic connectivity.
pub fn spectral_gap(graph: &Graph, max_iter: usize, tol: f64) -> f64 {
    let eigs = laplacian::laplacian_eigenvalues(graph, max_iter, tol);
    if eigs.len() < 2 {
        return 0.0;
    }
    // Spectral gap of Laplacian: λ₂ - λ₁ (but λ₁ = 0 for connected)
    eigs[1] - eigs[0]
}

/// Partition the graph using the Fiedler vector (sign-based bisection).
///
/// Returns two vertex sets based on the sign of the Fiedler vector values.
pub fn fiedler_partition(graph: &Graph, max_iter: usize, tol: f64) -> (Vec<usize>, Vec<usize>) {
    let result = fiedler(graph, max_iter, tol);
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    for (i, &v) in result.fiedler_vector.iter().enumerate() {
        if v >= 0.0 {
            positive.push(i);
        } else {
            negative.push(i);
        }
    }
    (positive, negative)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Graph;

    #[test]
    fn test_fiedler_path_graph() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let result = fiedler(&g, 1000, 1e-10);
        // P3: algebraic connectivity = 1
        assert!((result.algebraic_connectivity - 1.0).abs() < 0.2);
        assert_eq!(result.fiedler_vector.len(), 3);
    }

    #[test]
    fn test_algebraic_connectivity_complete() {
        let mut g = Graph::new(4);
        for i in 0..4 {
            for j in (i + 1)..4 {
                g.add_edge(i, j, 1.0);
            }
        }
        let ac = algebraic_connectivity(&g, 1000, 1e-10);
        // K4: algebraic connectivity = 4
        assert!(ac > 2.0);
    }

    #[test]
    fn test_fiedler_single_vertex() {
        let g = Graph::new(1);
        let result = fiedler(&g, 100, 1e-10);
        assert!((result.algebraic_connectivity).abs() < 1e-10);
    }

    #[test]
    fn test_is_connected_path() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        assert!(is_connected(&g));
    }

    #[test]
    fn test_is_not_connected() {
        let g = Graph::new(4); // no edges at all
        assert!(!is_connected(&g), "should be disconnected");
    }

    #[test]
    fn test_fiedler_partition() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let (pos, neg) = fiedler_partition(&g, 1000, 1e-10);
        assert!(!pos.is_empty());
        assert!(!neg.is_empty());
        assert_eq!(pos.len() + neg.len(), 4);
    }

    #[test]
    fn test_spectral_gap() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let gap = spectral_gap(&g, 500, 1e-8);
        assert!(gap >= 0.0);
    }

    #[test]
    fn test_normalized_fiedler() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let v = normalized_fiedler(&g, 1000, 1e-10);
        let nrm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((nrm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_fiedler_path_graph_exact_lambda2() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let result = fiedler(&g, 500, 1e-12);
        // The path P3 has the Laplacian spectrum {0, 1, 3}; λ₂ = 1.
        assert!(
            (result.algebraic_connectivity - 1.0).abs() < 1e-9,
            "{}",
            result.algebraic_connectivity
        );
    }

    #[test]
    fn test_fiedler_path_graph_closed_form_lambda2() {
        // λ₂ of the path P_n is 2 - 2 cos(pi / n).
        for n in 2..=8 {
            let mut g = Graph::new(n);
            for i in 0..(n - 1) {
                g.add_edge(i, i + 1, 1.0);
            }
            let result = fiedler(&g, 500, 1e-12);
            let expected = 2.0 - 2.0 * (std::f64::consts::PI / (n as f64)).cos();
            assert!(
                (result.algebraic_connectivity - expected).abs() < 1e-9,
                "P{}: {} vs {}",
                n,
                result.algebraic_connectivity,
                expected
            );
        }
    }

    #[test]
    fn test_fiedler_vector_orthogonal_to_constant() {
        let mut g = Graph::new(5);
        for i in 0..5 {
            g.add_edge(i, (i + 1) % 5, 1.0);
        }
        let v = normalized_fiedler(&g, 500, 1e-12);
        let product: f64 = v.iter().sum();
        assert!(product.abs() < 1e-9, "dot with ones = {}", product);
    }

    #[test]
    fn test_fiedler_vector_is_eigenvector_of_lambda2() {
        let mut g = Graph::new(6);
        for i in 0..6 {
            g.add_edge(i, (i + 1) % 6, 1.0);
        }
        let result = fiedler(&g, 500, 1e-12);
        let lap = crate::laplacian::combinatorial_laplacian(&g);
        for (i, row) in lap.iter().enumerate() {
            let product: f64 = row
                .iter()
                .zip(result.fiedler_vector.iter())
                .map(|(a, b)| a * b)
                .sum();
            let expected = result.algebraic_connectivity * result.fiedler_vector[i];
            assert!(
                (product - expected).abs() < 1e-8,
                "row {}: {} vs {}",
                i,
                product,
                expected
            );
        }
    }

    #[test]
    fn test_fiedler_matches_second_spectrum_eigenvalue() {
        let mut g = Graph::new(7);
        for i in 0..7 {
            g.add_edge(i, (i + 1) % 7, 1.0);
        }
        let result = fiedler(&g, 500, 1e-12);
        let eigs = crate::laplacian::laplacian_eigenvalues(&g, 500, 1e-12);
        assert!((result.algebraic_connectivity - eigs[1]).abs() < 1e-12);
    }

    #[test]
    fn test_fiedler_disconnected_has_zero_lambda2() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(2, 3, 1.0);
        let result = fiedler(&g, 500, 1e-12);
        assert_eq!(result.algebraic_connectivity, 0.0);
    }

    #[test]
    fn test_fiedler_complete_graph_lambda2() {
        let mut g = Graph::new(4);
        for i in 0..4 {
            for j in (i + 1)..4 {
                g.add_edge(i, j, 1.0);
            }
        }
        let result = fiedler(&g, 500, 1e-12);
        assert!(
            (result.algebraic_connectivity - 4.0).abs() < 1e-9,
            "{}",
            result.algebraic_connectivity
        );
    }

    #[test]
    fn test_fiedler_deterministic() {
        let mut g = Graph::new(6);
        for i in 0..6 {
            g.add_edge(i, (i + 1) % 6, 1.0);
        }
        let a = fiedler(&g, 500, 1e-12);
        let b = fiedler(&g, 500, 1e-12);
        assert_eq!(a.algebraic_connectivity, b.algebraic_connectivity);
        assert_eq!(a.fiedler_vector, b.fiedler_vector);
    }

    #[test]
    fn test_connected_component_count_triangle() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(0, 2, 1.0);
        assert_eq!(connected_component_count(&g, 500, 1e-8), 1);
    }

    #[test]
    fn test_connected_component_count_two_components() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(2, 3, 1.0);
        assert_eq!(connected_component_count(&g, 500, 1e-8), 2);
    }

    #[test]
    fn test_connected_component_count_edgeless() {
        let g = Graph::new(4);
        assert_eq!(connected_component_count(&g, 500, 1e-8), 4);
    }

    #[test]
    fn test_is_connected_two_components() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(2, 3, 1.0);
        assert!(!is_connected(&g));
    }

    #[test]
    fn test_spectral_gap_path3_is_lambda2() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let gap = spectral_gap(&g, 500, 1e-12);
        assert!((gap - 1.0).abs() < 1e-9, "{}", gap);
    }
}
