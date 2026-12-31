# graph-spectral

Version: **0.1.0** (`Cargo.toml`). Edition 2021. License: MIT.

Spectral graph helpers in Rust. `Cargo.toml` has an empty `[dependencies]` table, so the crate uses only `std`.

The crate builds adjacency and Laplacian matrices and runs power iteration. Several helpers that are named for the Fiedler vector or algebraic connectivity apply power iteration to the Laplacian itself. That iteration moves toward a largest remaining eigenvalue, not toward the second-smallest eigenvalue `λ₂`. Those limits are spelled out below.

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

`src/lib.rs` declares five public modules:

| Module | Contents |
|---|---|
| `spectrum` | Adjacency power iteration, top-k deflation, spectral radius, adjacency trace |
| `laplacian` | Combinatorial, symmetric normalized, and random-walk Laplacians; a full-spectrum attempt; trace; quadratic form |
| `fiedler` | Named Fiedler / algebraic-connectivity helpers, connectivity flag, component count, spectral gap, sign partition |
| `clustering` | Bisection, recursive k-way split, normalized cut, ratio cut, modularity |
| `cheeger` | Edge expansion, conductance, Fiedler sweep, exact subset search for `n ≤ 20`, spectral Cheeger bounds |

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

`laplacian::laplacian_eigenvalues` builds the combinatorial Laplacian, then repeats `n` times:

1. Run the helper named `shifted_power_iteration`.
2. Record the Rayleigh quotient.
3. Deflate by subtracting `λ v vᵀ`.

The returned list is then sorted ascending.

The helper takes a `_shift` argument and ignores it. The body is unshifted power iteration: multiply by the current matrix, normalize, repeat. Comments in the source mention Gershgorin bounds, inverse iteration, and “eigenvalue closest to zero”. The executed loop does not shift, does not invert, and does not use Gershgorin bounds.

Measured on 2026-12-30, `laplacian_eigenvalues` returns **all zeros** for every graph tried: the 3-, 4-, 5-, and 6-vertex paths and the triangle all give `[0, 0, …, 0]`. The reason is the start vector: `shifted_power_iteration` begins from `vec![1.0; n]`, the constant vector, which the Laplacian annihilates (`L·1 = 0`). The first iteration therefore produces a zero vector, the norm guard `wnorm < 1e-15` breaks out, and the recorded eigenvalue is `0.0`. Deflation then subtracts `0 · v vᵀ`, so the matrix is unchanged and every round repeats the same result. The final sort puts the collected zeros in order.

This is stronger than "approximate": the function does not return a spectrum at all on these graphs. The unit test on the 3-vertex path checks only that the list has length 3 and that the smallest absolute value is `< 0.5`. It does not check the path eigenvalues `0, 1, 3`.

`fiedler::connected_component_count` counts how many of those returned values satisfy `|λ| < max(tol, 0.1)`, and returns at least 1. Because the list is all zeros, every entry qualifies: measured on the triangle it returns **3** where the true component count is **1**, and on an edgeless 2-vertex graph it returns **2**.

`fiedler::spectral_gap` calls `laplacian_eigenvalues` and returns `eigs[1] - eigs[0]` when at least two values exist. The function comment says “difference between two largest eigenvalues of adjacency matrix”. The body uses the Laplacian list, not the adjacency spectrum. Measured on the 5-vertex path it returns **0**. The unit test only checks `gap >= 0`.

## Fiedler vector and algebraic connectivity

`fiedler::fiedler` builds the combinatorial Laplacian, starts from a vector orthogonal to the constant vector, then repeats:

- `w = L v`
- subtract the component of `w` along the constant vector
- normalize

The Rayleigh quotient `v · w` is stored as `algebraic_connectivity`, clamped below at 0. The last vector is stored as `fiedler_vector`.

Power iteration of `L` on the complement of the constants converges toward the **largest** remaining Laplacian eigenvalue, not toward `λ₂`. The Fiedler vector is an eigenvector of `λ₂`. The source comments describe the second-smallest eigenvalue. The loop multiplies by `L`.

Measured on 2026-12-30 against an exact Jacobi spectrum of the same matrices, on path graphs:

| Graph | helper `algebraic_connectivity` | exact `λ₂` | exact `λ_max` |
|---|---:|---:|---:|
| P3 | 1.000 | 1.000 | 3.000 |
| P4 | 3.414 | 0.586 | 3.414 |
| P5 | 2.618 | 0.382 | 3.618 |
| P6 | 3.732 | 0.268 | 3.732 |
| P7 | 3.247 | 0.198 | 3.802 |
| P8 | 3.848 | 0.152 | 3.848 |

The returned vector's Rayleigh quotient matches the returned scalar in every case, so the helper is self-consistent and simply computes the wrong eigenvalue. On P3 the start vector `[-1, 0, 1]` is already an eigenvector of eigenvalue 1, which is why that row happens to be right.

The same multiply-by-`L` loop, without the Rayleigh-quotient update, is copied into:

- `clustering::compute_fiedler_vector` (comment says “inverse iteration with deflation”)
- `cheeger::compute_fiedler_for_cheeger`

`algebraic_connectivity` returns the Fiedler helper’s stored value. `normalized_fiedler` returns that helper’s vector. `fiedler_partition` splits vertices by the sign of that vector. `is_connected` returns true when `algebraic_connectivity(..., 500, 1e-8) > 1e-6`.

Why some Fiedler tests can still pass:

- On the 3-vertex path, the start vector `[-1, 0, 1]` is already an eigenvector of eigenvalue 1, so the iteration can stay there. The test accepts algebraic connectivity within `0.2` of 1. The path Laplacian eigenvalues are `0, 1, 3`. If the iteration left that start vector, it would move toward 3.
- On `K₄`, every non-constant eigenvalue is 4, so `ac > 2.0` does not distinguish `λ₂` from `λ_max`.
- The disconnected test uses an edgeless 4-vertex graph, whose Laplacian is zero, so the stored value is 0.
- The partition test only checks that both sides are nonempty and that the sizes sum to 4.
- The normalized-Fiedler test only checks Euclidean norm 1.

`is_connected` on a connected path can return true because the stored value is positive, even when that value is a large Laplacian eigenvalue rather than `λ₂`.

## Clustering

Implemented functions:

- `spectral_bisection`: split at the median of `compute_fiedler_vector`
- `spectral_k_clustering`: recursive bisection of the current largest cluster
- `normalized_cut`, `ratio_cut`, `modularity`

`src/clustering.rs` contains **0 of 34** `#[test]` functions.

Recursive k-way clustering rebuilds an undirected subgraph by calling `add_edge` once for every neighbor that remains in the cluster. On an undirected graph, `add_edge` already inserts the reverse pair, so each undirected subgraph edge is stored twice. Degrees and the subgraph Laplacian then see doubled weights.

`normalized_cut` and `ratio_cut` count each undirected cut edge once and ignore the stored weight (`cut += 1`). Volume in `normalized_cut` uses `degree`, which does sum weights. `modularity` adds `1.0` for each neighbor in the same cluster and ignores the stored weight.

Bisection of an empty graph returns 0 clusters. `k == 0` also returns an empty assignment. `k == 1` puts every vertex in cluster 0.

## Cheeger helpers

`edge_expansion(S)` returns `|∂S| / min(|S|, |V\S|)`. The boundary count increments once per stored neighbor outside `S`. Empty `S` or `S = V` returns 0. Tests check expansion 1 for an endpoint of the 3-vertex path and expansion 2 for the middle vertex.

`conductance(S)` returns unweighted `|∂S| / min(vol(S), vol(V\S))`, with volume equal to the sum of degrees.

`approximate_cheeger` sorts vertices by `compute_fiedler_for_cheeger`, tries every prefix cut, and keeps the prefix of smallest edge expansion. The path-graph test checks only that the returned expansion is positive and that both sides of the partition are nonempty.

`exact_cheeger` enumerates nonempty proper subsets when `1 < n ≤ 20` and returns the minimum edge expansion. For `n ≤ 1` or `n > 20` it returns `0.0`. Tests check expansion 1 on the 3-vertex path and expansion 2 on the triangle.

`cheeger_from_fiedler` does not compute a Fiedler vector. It calls `laplacian_eigenvalues`, takes the second entry of the sorted list as `λ₂`, and returns

```
(λ₂ / 2, sqrt(2 λ₂))
```

The source comment writes `λ₂/2 ≤ h(G) ≤ √(2λ₂)`. That pair of inequalities is the usual statement for the **normalized** Laplacian. The eigenvalues used here come from the **combinatorial** Laplacian. And because that list is all zeros, `eigs[1]` is `0.0`: measured on the 5-vertex path and on the triangle the helper returns `(0.0, 0.0)`. The bound test only checks `lower ≥ 0` and `upper ≥ lower`, so `(0.0, 0.0)` passes.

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

- Named Fiedler helpers power-iterate `L` after removing the constant component. That targets a largest remaining Laplacian eigenvalue, not `λ₂`.
- Clustering and Cheeger sweeps use the same multiply-by-`L` iteration.
- `laplacian_eigenvalues` returns all zeros on the paths and triangle measured. Its start vector is the constant vector, which the Laplacian annihilates, so every round breaks out immediately with eigenvalue 0. The `_shift` argument is unused. The 3-vertex path test does not check eigenvalues 1 and 3.
- `connected_component_count` therefore over-counts: 3 on the triangle, where the true count is 1. `spectral_gap` returns 0.
- `cheeger_from_fiedler` applies normalized-Laplacian Cheeger formulas to combinatorial eigenvalues from `laplacian_eigenvalues`.
- `exact_cheeger` returns `0.0` for `n > 20`.
- Clustering has no unit tests. Recursive subgraph construction double-inserts undirected edges.
- Cut, ratio-cut, modularity, expansion, and conductance treat edges as unweighted in the cut count.
- Directed graphs are accepted by `Graph` and are not rejected by the spectral helpers.
- Isolated vertices: `L_sym` still writes 1 on the diagonal; `L_rw` writes an identity row.

## Install

```toml
[dependencies]
graph-spectral = "0.1.0"
```

`Cargo.toml` lists an empty `[dependencies]` table.

## Tests

The crate source contains **34** `#[test]` functions:

| File | `#[test]` count |
|---|---:|
| `src/spectrum.rs` | 10 of 34 |
| `src/laplacian.rs` | 8 of 34 |
| `src/fiedler.rs` | 8 of 34 |
| `src/cheeger.rs` | 8 of 34 |
| `src/clustering.rs` | 0 of 34 |
| `src/lib.rs` | 0 of 34 |

There is no `tests/` directory. The table counts `#[test]` functions in the source.

## Proving ground

Measured on the ProArt proving ground, 2026-12-27:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 34 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 3 warning lines.
- no example/bench in repo; test counts above are the measured record.

Re-run on 2026-12-30 while reviewing this README: cargo test gave 34 passed, 0 failed, and 0 doc-tests. The path-graph `algebraic_connectivity` and `laplacian_eigenvalues` numbers in this README were measured against an exact Jacobi eigensolver, not copied from a previous document.

## License

MIT, matching `Cargo.toml`.
