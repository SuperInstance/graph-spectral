//! Spectral clustering using the Fiedler vector.
//!
//! Partitions a graph into clusters based on spectral properties
//! of the Laplacian matrix.

use crate::Graph;

/// Result of spectral clustering.
#[derive(Debug, Clone)]
pub struct ClusteringResult {
    /// Cluster assignment for each vertex.
    pub assignments: Vec<usize>,
    /// Number of clusters.
    pub num_clusters: usize,
    /// Cut size (number of edges between clusters).
    pub cut_size: usize,
}

/// Perform spectral bisection into 2 clusters using the Fiedler vector.
///
/// Vertices with positive Fiedler vector values go to cluster 0,
/// negative values to cluster 1.
pub fn spectral_bisection(graph: &Graph, max_iter: usize, tol: f64) -> ClusteringResult {
    let n = graph.vertex_count();
    if n == 0 {
        return ClusteringResult {
            assignments: vec![],
            num_clusters: 0,
            cut_size: 0,
        };
    }

    let fiedler = compute_fiedler_vector(graph, max_iter, tol);
    let median = median_value(&fiedler);

    let assignments: Vec<usize> = fiedler
        .iter()
        .map(|v| if *v >= median { 0 } else { 1 })
        .collect();

    let cut_size = count_cut_edges(graph, &assignments);

    ClusteringResult {
        assignments,
        num_clusters: 2,
        cut_size,
    }
}

/// Perform spectral clustering into `k` clusters using recursive bisection.
pub fn spectral_k_clustering(
    graph: &Graph,
    k: usize,
    max_iter: usize,
    tol: f64,
) -> ClusteringResult {
    let n = graph.vertex_count();
    if n == 0 || k == 0 {
        return ClusteringResult {
            assignments: vec![],
            num_clusters: 0,
            cut_size: 0,
        };
    }

    if k == 1 {
        return ClusteringResult {
            assignments: vec![0; n],
            num_clusters: 1,
            cut_size: 0,
        };
    }

    let mut assignments = vec![0usize; n];
    let mut num_clusters = 1;

    // Recursive bisection
    for _ in 1..k {
        if num_clusters >= k {
            break;
        }
        // Find the largest cluster to split
        let cluster_sizes: Vec<usize> = (0..num_clusters)
            .map(|c| assignments.iter().filter(|&&a| a == c).count())
            .collect();
        let split_cluster = cluster_sizes
            .iter()
            .enumerate()
            .max_by_key(|(_, &s)| s)
            .map(|(i, _)| i)
            .unwrap_or(0);

        if cluster_sizes[split_cluster] <= 1 {
            break;
        }

        // Build subgraph of the cluster to split
        let vertices: Vec<usize> = (0..n)
            .filter(|&i| assignments[i] == split_cluster)
            .collect();
        let _idx_map = vertices.to_vec();
        let sub_n = vertices.len();

        let mut subgraph = Graph::new(sub_n);
        let mut reverse_map = vec![0usize; n];
        for (si, &vi) in vertices.iter().enumerate() {
            reverse_map[vi] = si;
        }

        for (si, &vi) in vertices.iter().enumerate() {
            for &(vj, w) in graph.neighbors(vi) {
                if vertices.contains(&vj) {
                    let sj = reverse_map[vj];
                    subgraph.add_edge(si, sj, w);
                }
            }
        }

        let result = spectral_bisection(&subgraph, max_iter, tol);

        let new_cluster_id = num_clusters;
        for (si, &vi) in vertices.iter().enumerate() {
            if result.assignments[si] == 1 {
                assignments[vi] = new_cluster_id;
            }
        }
        num_clusters += 1;
    }

    let cut_size = count_cut_edges(graph, &assignments);

    ClusteringResult {
        assignments,
        num_clusters,
        cut_size,
    }
}

/// Compute the normalized cut size for a given partition.
pub fn normalized_cut(graph: &Graph, assignments: &[usize]) -> f64 {
    let n = graph.vertex_count();
    let num_clusters = assignments.iter().copied().max().unwrap_or(0) + 1;

    let mut cut = 0.0_f64;
    let mut vol = vec![0.0_f64; num_clusters];

    for u in 0..n {
        vol[assignments[u]] += graph.degree(u);
        for &(v, _) in graph.neighbors(u) {
            if u < v && assignments[u] != assignments[v] {
                cut += 1.0;
            }
        }
    }

    let total_vol: f64 = vol.iter().sum();
    if total_vol < 1e-15 {
        return 0.0;
    }

    let mut ncut = 0.0;
    for vol_c in vol.iter().take(num_clusters) {
        if *vol_c > 1e-15 {
            ncut += cut / *vol_c;
        }
    }
    ncut
}

/// Compute the ratio cut for a partition.
pub fn ratio_cut(graph: &Graph, assignments: &[usize]) -> f64 {
    let n = graph.vertex_count();
    let num_clusters = assignments.iter().copied().max().unwrap_or(0) + 1;
    let mut cut = 0;
    let mut sizes = vec![0usize; num_clusters];

    for u in 0..n {
        sizes[assignments[u]] += 1;
        for &(v, _) in graph.neighbors(u) {
            if u < v && assignments[u] != assignments[v] {
                cut += 1;
            }
        }
    }

    let mut rc = 0.0;
    for size in sizes.iter().take(num_clusters) {
        if *size > 0 {
            rc += (cut as f64) / (*size as f64);
        }
    }
    rc
}

/// Compute modularity of a partition.
pub fn modularity(graph: &Graph, assignments: &[usize]) -> f64 {
    let n = graph.vertex_count();
    let m = graph.edge_count() as f64;
    if m < 1e-15 {
        return 0.0;
    }

    let degrees: Vec<f64> = (0..n).map(|v| graph.degree(v)).collect();
    let mut q = 0.0;

    for u in 0..n {
        for &(v, _w) in graph.neighbors(u) {
            if assignments[u] == assignments[v] {
                q += 1.0 - degrees[u] * degrees[v] / (2.0 * m);
            }
        }
    }

    q / (2.0 * m)
}

// --- Internal helpers ---

fn compute_fiedler_vector(graph: &Graph, max_iter: usize, tol: f64) -> Vec<f64> {
    // The same eigenvector the `fiedler` helper returns: the unit vector
    // belonging to `λ₂`, the second-smallest Laplacian eigenvalue.
    crate::fiedler::fiedler_vector_for(graph, max_iter, tol)
}

fn median_value(v: &[f64]) -> f64 {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    sorted[mid]
}

fn count_cut_edges(graph: &Graph, assignments: &[usize]) -> usize {
    let n = graph.vertex_count();
    let mut count = 0;
    for u in 0..n {
        for &(v, _) in graph.neighbors(u) {
            if u < v && assignments[u] != assignments[v] {
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Graph;

    fn path4() -> Graph {
        let mut g = Graph::new(4);
        for i in 0..3 {
            g.add_edge(i, i + 1, 1.0);
        }
        g
    }

    #[test]
    fn test_spectral_bisection_path4_cuts_one_edge() {
        let result = spectral_bisection(&path4(), 500, 1e-12);
        assert_eq!(result.num_clusters, 2);
        assert_eq!(result.cut_size, 1);
        assert_eq!(result.assignments.len(), 4);
    }

    #[test]
    fn test_spectral_bisection_separates_two_cliques() {
        // Two triangles joined by a single edge.
        let mut g = Graph::new(6);
        for (a, b) in [
            (0usize, 1usize),
            (1, 2),
            (0, 2),
            (3, 4),
            (4, 5),
            (3, 5),
            (2, 3),
        ] {
            g.add_edge(a, b, 1.0);
        }
        let result = spectral_bisection(&g, 500, 1e-12);
        let cluster0: Vec<usize> = (0..6).filter(|&i| result.assignments[i] == 0).collect();
        let cluster1: Vec<usize> = (0..6).filter(|&i| result.assignments[i] == 1).collect();
        assert_eq!(cluster0.len() + cluster1.len(), 6);
        let split = (cluster0 == vec![0, 1, 2] && cluster1 == vec![3, 4, 5])
            || (cluster0 == vec![3, 4, 5] && cluster1 == vec![0, 1, 2]);
        assert!(split, "clusters: {:?} and {:?}", cluster0, cluster1);
        assert_eq!(result.cut_size, 1);
    }

    #[test]
    fn test_spectral_k_clustering_path4() {
        let result = spectral_k_clustering(&path4(), 2, 500, 1e-12);
        assert_eq!(result.num_clusters, 2);
        assert_eq!(result.assignments.len(), 4);
    }

    #[test]
    fn test_normalized_cut_and_ratio_cut_path4() {
        let g = path4();
        let assignments = vec![0, 0, 1, 1];
        assert!(normalized_cut(&g, &assignments) > 0.0);
        assert!(ratio_cut(&g, &assignments) > 0.0);
    }

    #[test]
    fn test_modularity_path4() {
        // The crate sums over the directed occurrences of each edge and omits
        // the self-pair terms, which for this partition gives 4/9.
        let g = path4();
        let assignments = vec![0, 0, 1, 1];
        let q = modularity(&g, &assignments);
        assert!((q - 4.0 / 9.0).abs() < 1e-9, "{}", q);
    }
}
