# graph-spectral

Version: **0.1.1** (`Cargo.toml`). Edition 2021. License: MIT.

Spectral graph helpers in Rust. `Cargo.toml` has an empty `[dependencies]` table, so the crate uses only `std`.

The crate builds adjacency and Laplacian matrices, and computes graph spectra with a self-contained dense Jacobi eigensolver (`src/jacobi.rs`). The helpers named for the Fiedler vector or algebraic connectivity return the genuine second-smallest Laplacian eigenvalue `λ₂` and its eigenvector.

## Graph type

`Graph` stores an adjacency list of `(neighbor, weight)` pairs.

- `Graph::new(n)` builds an undirected graph.
- `Graph::new_directed(n)` builds a directed graph.
- `add_edge(u, v, weight)` panics if `u` or `v` is out of range. On an undirected graph with `u != v`, the reverse pair is stored as well.
- `degree(v)` sums incident weights.
- `adjacency_matrix()` returns a dense `n × n` matrix and adds weights if a pair is stored more than once.
- `edge_count()` sums adjacency-list lengths, then divides by 2 on undirected graphs.

Laplacian construction, clustering, Cheeger helpers, and Fiedler helpers all read this adjacency list. They do not reject directed graphs.

## Modules

`src/lib.rs` declares five public modules and one private module:

| Module | Contents |
|---|---|
| `spectrum` | Adjacency power iteration, top-k deflation, spectral radius, adjacency trace |
| `laplacian` | Combinatorial, symmetric normalized, and random-walk Laplacians; the full Laplacian spectrum; trace; quadratic form |
| `fiedler` | Named Fiedler / algebraic-connectivity helpers, connectivity flag, component count, spectral gap, sign partition |
| `clustering` | Bisection, recursive k-way split, normalized cut, ratio cut, modularity |
| `cheeger` | Edge expansion, conductance, Fiedler sweep, exact subset search for `n ≤ 20`, spectral Cheeger bounds |
| `jacobi` (private) | Dense symmetric eigendecomposition used by `laplacian` |

## Laplacian matrices

These constructors match the usual formulas on the stored adjacency matrix `A` and degree matrix `D`:

- `combinatorial_laplacian`: `L = D - A`
- `normalized_laplacian`: `L_sym = I - D^{-1/2} A D^{-1/2}`, with each square-root degree replaced by `max(sqrt(d), 1e-15)`
- `random_walk_laplacian`: `L_rw = I - D^{-1} A`. If a degree is `≤ 1e-15`, that row stays the corresponding identity row

`laplacian_trace` sums the combinatorial diagonal. `quadratic_form` returns `xᵀ L x` for the combinatorial Laplacian.

Path-graph tests check combinatorial entries of the 3-vertex path, zero row sums on a 4-vertex path, unit diagonal of `L_sym` on a 3-vertex path, and `L_rw` entries of a single undirected edge.

## Spectrum of the adjacency matrix

`spectrum::power_iteration` and `spectrum::dominant_eigenvalue` apply power iteration to a matrix, or to the adjacency matrix. For a symmetric adjacency matrix this targets an eigenvalue of largest magnitude, which is the right direction for the spectral radius of a nonnegative adjacency matrix.

`spectral_radius` returns the absolute value of that dominant adjacency eigenvalue, using 1000 iterations and tolerance `1e-10`.

`top_k_eigenvalues` repeats power iteration and deflates by `λ v vᵀ` after normalizing `v`. It returns `min(k, n)` pairs.

Tests on adjacency eigenvalues:

- empty graph: eigenvalue 0 and empty vector
- one vertex: eigenvalue near 0
- one undirected edge: dominant eigenvalue near 1 within `1e-6`
- triangle: dominant eigenvalue near 2 within `1e-4`
- 4-cycle spectral radius near 2 within `0.1`
- top-2 on the 3-vertex path: largest value within `0.5` of `√2`
- star with 3 leaves: dominant eigenvalue within `0.5` of `√3`

## Laplacian eigenvalues

`laplacian::laplacian_eigenvalues` builds the combinatorial Laplacian, symmetrizes it, and runs a dense Jacobi eigendecomposition (`src/jacobi.rs`). The returned list is the `n` eigenvalues of `L = D - A` in non-decreasing order, together with their unit eigenvectors.

The Jacobi solver applies one plane rotation per off-diagonal entry per sweep. The rotation order is fixed and the eigenvector signs are normalized, so the same matrix always yields the same numbers. `max_iter` bounds the number of sweeps and is clamped to `8..=100`; `tol` is the convergence threshold on the off-diagonal Frobenius norm, measured relative to the largest magnitude in the matrix.

Eigenvalues whose magnitude is at most `max(tol, 1e-12) × scale`, where `scale` is the largest magnitude in the spectrum, are reported as exactly `0.0`. This removes round-off noise around the zero eigenvalues carried by disconnected components.

Measured on 2026-12-30, the returned spectra match the closed forms for known graphs:

| Graph | `laplacian_eigenvalues` | Closed form |
|---|---|---|
| P3 | `[0, 1, 3]` | `2 - 2cos(kπ/3)`, `k = 0, 1, 2` |
| P4 | `[0, 0.5858, 2, 3.4142]` | `2 - 2cos(kπ/4)`, `k = 0..3` |
| P5 | `[0, 0.3820, 1.3820, 2.6180, 3.6180]` | `2 - 2cos(kπ/5)`, `k = 0..4` |
| P8 | `[0, 0.1522, 0.5858, 1.2346, 2, 2.7654, 3.4142, 3.8478]` | `2 - 2cos(kπ/8)`, `k = 0..7` |
| K3 | `[0, 3, 3]` | `{0, n}` with `n` of multiplicity `n-1` |
| C4 | `[0, 2, 2, 4]` | `2 - 2cos(2πk/4)`, `k = 0..3` |

The path spectrum is pinned against `2 - 2cos(kπ/n)` for `n = 2..8`, the cycle spectrum against `2 - 2cos(2πk/n)` for `n = 3..10`, and the complete-graph spectrum against `{0, n}` for `n = 2..6`. Each comparison is over all `n` eigenvalues, not a spot check of `λ₂`.

A connected graph has one zero eigenvalue and `λ₂ > 0`; a disconnected graph has as many zero eigenvalues as it has connected components. Measured: the triangle returns 1 zero eigenvalue, the 5-vertex path returns 1, two disjoint edges return 2, and the edgeless 4-vertex graph returns 4.

## Fiedler vector and algebraic connectivity

`fiedler::fiedler` eigendecomposes the combinatorial Laplacian and returns the eigenvector belonging to `λ₂`, the second-smallest eigenvalue, together with that eigenvalue as `algebraic_connectivity`. The returned vector is unit length.

For a disconnected graph `λ₂` is `0.0` and the returned vector is the second null vector of the Laplacian, which is orthogonal to the constant vector.

`algebraic_connectivity` returns that eigenvalue alone. `normalized_fiedler` returns that vector. `fiedler_partition` splits vertices by the sign of that vector. `is_connected` returns true when `algebraic_connectivity(..., 500, 1e-8) > 0.0`.

Measured on 2026-12-30, `algebraic_connectivity` agrees with the closed-form `λ₂` of the path graphs:

| Graph | helper `algebraic_connectivity` | closed form `2 - 2cos(π/n)` |
|---|---:|---:|
| P3 | 1.000000 | 1.000000 |
| P4 | 0.585786 | 0.585786 |
| P5 | 0.381966 | 0.381966 |
| P6 | 0.267949 | 0.267949 |
| P7 | 0.198062 | 0.198062 |
| P8 | 0.152241 | 0.152241 |

The Fiedler vector is orthogonal to the constant vector on the 5-cycle: the measured dot product with the constant vector is 2.220e-16. On the 6-cycle it satisfies `L v = λ₂ v` component-wise, with a measured maximum absolute residual of 3.109e-15 and `λ₂ = 1.000000000000000`. On the complete graph `K₄`, `λ₂ = 4`.

`connected_component_count` counts the eigenvalues that are zero under the same numerical zero threshold the spectrum helper uses, and returns at least 1. Measured: the triangle returns 1, the 5-vertex path returns 1, two disjoint edges return 2, and the edgeless 4-vertex graph returns 4.

`spectral_gap` calls `laplacian_eigenvalues` and returns `eigs[1] - eigs[0]`, the difference between the two smallest Laplacian eigenvalues. For a connected graph `λ₁ = 0`, so the gap is the algebraic connectivity. Measured on the 5-vertex path: 0.381966.

`clustering::compute_fiedler_vector` and `cheeger::compute_fiedler_for_cheeger` both call the same `fiedler` helper, so the clustering and Cheeger sweeps see the same `λ₂` eigenvector.

## Clustering

Implemented functions:

- `spectral_bisection`: split at the median of `compute_fiedler_vector`
- `spectral_k_clustering`: recursive bisection of the current largest cluster
- `normalized_cut`, `ratio_cut`, `modularity`

Recursive k-way clustering rebuilds an undirected subgraph by calling `add_edge` once for every neighbor that remains in the cluster. On an undirected graph, `add_edge` already inserts the reverse pair, so each undirected subgraph edge is stored twice. Degrees and the subgraph Laplacian then see doubled weights.

`normalized_cut` and `ratio_cut` count each undirected cut edge once and ignore the stored weight (`cut += 1`). Volume in `normalized_cut` uses `degree`, which does sum weights. `modularity` adds `1.0` for each neighbor in the same cluster and ignores the stored weight.

Bisection of an empty graph returns 0 clusters. `k == 0` also returns an empty assignment. `k == 1` puts every vertex in cluster 0.

## Cheeger helpers

`edge_expansion(S)` returns `|∂S| / min(|S|, |VS|)`. The boundary count increments once per stored neighbor outside `S`. Empty `S` or `S = V` returns 0. Tests check expansion 1 for an endpoint of the 3-vertex path and expansion 2 for the middle vertex.

`conductance(S)` returns unweighted `|∂S| / min(vol(S), vol(VS))`, with volume equal to the sum of degrees.

`approximate_cheeger` sorts vertices by the Fiedler vector value and tries every prefix cut, and keeps the prefix of smallest edge expansion. Measured: on the 3-vertex path it returns 1, matching `exact_cheeger`; on the 4-vertex path it returns 0.5, matching `exact_cheeger`.

`exact_cheeger` enumerates nonempty proper subsets when `1 < n ≤ 20` and returns the minimum edge expansion. For `n ≤ 1` or `n > 20` it returns `0.0`. Tests check expansion 1 on the 3-vertex path and expansion 2 on the triangle.

`cheeger_from_fiedler` does not compute a Fiedler vector. It calls `laplacian_eigenvalues`, takes the second entry of the sorted list as `λ₂`, and returns

```
(λ₂ / 2, sqrt(2 λ₂))
```

The source comment writes `λ₂/2 ≤ h(G) ≤ √(2λ₂)`. That pair of inequalities is the usual statement for the **normalized** Laplacian. The eigenvalues used here come from the **combinatorial** Laplacian, so the bounds are not the standard Cheeger inequalities for the quantity `h(G)` this crate defines. Measured on the 4-vertex path the helper returns `(0.2929, 1.0824)`; on the 5-vertex path, `(0.1910, 0.8740)`.

## Usage

These functions exist. Values named algebraic connectivity or Cheeger bounds are the outputs of the helpers described above.

```rust
use graph_spectral::{Graph, fiedler, clustering, cheeger, spectrum};

let mut g = Graph::new(5);
g.add_edge(0, 1, 1.0);
g.add_edge(1, 2, 1.0);
g.add_edge(2, 3, 1.0);
g.add_edge(3, 4, 1.0);

let ac = fiedler::algebraic_connectivity(&g, 1000, 1e-10);
println!("algebraic_connectivity helper: {ac}");

let result = clustering::spectral_bisection(&g, 1000, 1e-10);
println!("Cut size: {}", result.cut_size);

let (lower, upper) = cheeger::cheeger_from_fiedler(&g, 1000, 1e-10);
println!("Cheeger helper bounds: [{lower}, {upper}]");

let (eigval, eigvec) = spectrum::dominant_eigenvalue(&g, 1000, 1e-10);
println!("Dominant adjacency eigenvalue: {eigval}");
```

## Limits

- `laplacian_eigenvalues` is a dense O(n³) eigensolver with O(n²) memory. It is suited to small and medium graphs, not to large ones.
- `max_iter` is a sweep budget, clamped to `8..=100` sweeps. It is not an iteration count in the power-iteration sense.
- Eigenvalues within `max(tol, 1e-12) × scale` of zero are reported as exactly `0.0`. `is_connected` calls the spectrum with `tol = 1e-8`, so a connected graph whose `λ₂` falls below that threshold relative to `scale` is reported as disconnected.
- For a directed graph the combinatorial Laplacian is not symmetric and can have complex eigenvalues, so the helper eigendecomposes the symmetrized matrix `(L + L^T) / 2`. That symmetrized matrix is not the Laplacian of the symmetrized graph and need not be positive semidefinite; measured on the directed 3-vertex path it returns `[-0.2406, 0.6556, 1.5850]`.
- `cheeger_from_fiedler` applies normalized-Laplacian Cheeger formulas to combinatorial eigenvalues, as described above.
- `exact_cheeger` returns `0.0` for `n > 20`.
- Cut, ratio-cut, modularity, expansion, and conductance treat edges as unweighted in the cut count.
- Recursive k-way clustering double-inserts undirected edges in the rebuilt subgraph.
- Isolated vertices: `L_sym` still writes 1 on the diagonal; `L_rw` writes an identity row.

## Install

```toml
[dependencies]
graph-spectral = "0.1.1"
```

`Cargo.toml` lists an empty `[dependencies]` table.

## Tests

The crate source contains **67** `#[test]` functions:

| File | `#[test]` count |
|---|---:|
| `src/fiedler.rs` | 21 of 67 |
| `src/laplacian.rs` | 15 of 67 |
| `src/cheeger.rs` | 11 of 67 |
| `src/spectrum.rs` | 10 of 67 |
| `src/clustering.rs` | 5 of 67 |
| `src/jacobi.rs` | 5 of 67 |
| `src/lib.rs` | 0 of 67 |

There is no `tests/` directory. The table counts `#[test]` functions in the source.

## Proving ground

Measured on the ProArt proving ground, 2026-12-30, on the 0.1.1 tree:

- cargo test (stable): 67 passed, 0 failed; 0 doc-tests.
- cargo clippy --all-targets -- -D warnings: clean, 0 warnings, on stable 1.99.1 and on 1.101.0.
- cargo fmt --all -- --check: clean.
- cargo +1.70.0 test: 67 passed, 0 failed (Cargo.lock moved aside for the run and restored byte-identical, md5 `fb84fca4fa65c57febac0cf8ab7be5ed`).
- The packaged `graph-spectral-0.1.1.crate` tarball builds and its tests give 67 passed, 0 failed.
- no example/bench in repo; the test counts above are the measured record.

Re-run on 2026-12-30 while finishing this fix: the two failures reported by the earlier worker were in its own newly added tests, not in the implementation. The eigenpair-residual test compared every row of the matrix against the first eigenvector component instead of the matching component, and the Cheeger path test expected 1.0 where the brute-force search over all 14 nonempty proper subsets of the 4-vertex path gives 0.5. Both tests were corrected against independently computed ground truth, and the Cheeger test now also asserts that the Fiedler sweep agrees with the brute-force `exact_cheeger` value. The Laplacian spectra in this README were measured against the 0.1.1 implementation, not copied from a previous document.

## License

MIT, matching `Cargo.toml`.
