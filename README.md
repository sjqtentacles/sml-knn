# sml-knn

k-Nearest-Neighbors **classification** and **regression** in pure Standard ML,
built on top of [`sml-kdtree`](https://github.com/sjqtentacles/sml-kdtree) for
the spatial search. `sml-knn` is purely the **label-aggregation layer**: the
nearest-neighbor *search* is done by the vendored `sml-kdtree` (a balanced k-d
tree with a deterministic `knn` query), and this library turns the neighbors
that search returns into a prediction — **majority vote** for classification and
**(inverse-distance weighted) averaging** for regression. It does **not**
reimplement any spatial index. No FFI, no external dependencies at runtime, and
**deterministic**, byte-identically under both [MLton](http://mlton.org/) and
[Poly/ML](https://www.polyml.org/).

[![CI](https://github.com/sjqtentacles/sml-knn/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-knn/actions/workflows/ci.yml)

## Relationship to sml-kdtree (no overlap)

`sml-kdtree` answers the geometric question *"which training points are
nearest to this query?"* `sml-knn` answers the learning question *"given those
neighbors and their labels, what should I predict?"* The split is strict:

| concern | lives in |
| --- | --- |
| build the spatial index, run `knn`, NN, radius, box queries | `sml-kdtree` (vendored) |
| majority vote, vote distribution, mean / weighted mean over neighbors | `sml-knn` (this repo) |

`Knn.fitClassifier` / `Knn.fitRegressor` simply build a `KdTree` whose entry
payloads are the labels / targets; `classify` and `predict` call
`KdTree.knn k` and aggregate the result. There is no duplicate spatial code.

## Status

- 70 assertions, green on MLton and Poly/ML.
- Basis-library + vendored `sml-kdtree` only; deterministic across compilers.
- Vendors `sml-kdtree` (Layout B) under
  `lib/github.com/sjqtentacles/sml-kdtree/`, so the repo builds standalone.

## Purity

No FFI, no IO inside the library, no wall-clock, no ambient randomness, and no
threads. The same training set plus the same query always produce the same
prediction across runs, machines, and compilers — the test suite and the demo
are byte-identical under MLton and Poly/ML. Regression outputs are `real`, so
tests compare them through an explicit tolerance (`Support.approx` /
`Support.approxTol`), never string or structural equality on reals.
Classification labels are `string`s and compare exactly.

## Install

With [`smlpkg`](https://github.com/diku-dk/smlpkg):

```
smlpkg add github.com/sjqtentacles/sml-knn
smlpkg sync
```

Include the MLB from your own (it pulls in the vendored `sml-kdtree`):

```
local
  $(SML_LIB)/basis/basis.mlb
  lib/github.com/sjqtentacles/sml-knn/... (via smlpkg)
in
  ...
end
```

This brings `structure Knn` (and the vendored `KdTree`) into scope.

## Quick start

```sml
(* classification: fit on (point, label) pairs, then vote *)
val clf = Knn.fitClassifier
  [ ([0.0, 0.0], "red"),  ([1.0, 1.0], "red")
  , ([8.0, 8.0], "blue"), ([9.0, 9.0], "blue") ]

val c  = Knn.classify clf {k = 3} [0.5, 0.5]        (* "red" *)
val ds = Knn.classifyDist clf {k = 3} [0.5, 0.5]    (* [("red", 2), ("blue", 1)] *)

(* regression: fit on (point, target) pairs, then average *)
val reg = Knn.fitRegressor
  (List.tabulate (11, fn i =>
     let val x = Real.fromInt i in ([x], 3.0 * x + 1.0) end))

val m = Knn.predict reg {k = 3, weighted = false} [5.0]   (* 16.0  (mean)        *)
val w = Knn.predict reg {k = 2, weighted = true}  [3.4]   (* 11.2  (dist-weighted)*)
```

## API (`signature KNN`)

```sml
type point = real list
type classifier
type regressor
exception Empty
exception InvalidPoint of string

(* classification *)
val fitClassifier : (point * string) list -> classifier
val sizeC         : classifier -> int
val classify      : classifier -> {k : int} -> point -> string
val classifyDist  : classifier -> {k : int} -> point -> (string * int) list

(* regression *)
val fitRegressor  : (point * real) list -> regressor
val sizeR         : regressor -> int
val predict       : regressor -> {k : int, weighted : bool} -> point -> real
```

### Conventions

- **Neighbor search.** `classify`/`predict` delegate to `KdTree.knn k`, which
  returns the `k` nearest training entries sorted ascending by `(distance,
  input-index)`. `sml-knn` consumes that order directly, so its behavior is as
  deterministic as the k-d tree.
- **Classification tie-break.** When two or more labels share the maximum vote
  count, the **lexicographically smallest label** wins (`String.compare`),
  independent of insertion order and of the neighbors' distances — a total,
  reproducible rule. `classifyDist` returns the full vote distribution sorted
  by count descending then label ascending, so the head is exactly the label
  `classify` returns.
- **Regression.** `predict … {weighted = false}` is the plain mean of the
  neighbors' targets; `{weighted = true}` is the inverse-distance-weighted mean
  (weight `= 1 / euclidean-distance`). If one or more neighbors coincide
  exactly with the query (distance 0) under the weighted scheme, those exact
  matches **dominate**: the prediction is their mean (avoiding division by
  zero).
- **Empty / degenerate.** Fitting from `[]` yields an empty model whose queries
  raise `Empty`; `k <= 0` also raises `Empty` (no neighbors to aggregate).
  Ragged points (differing dimensions) raise `KdTree.Dim` at fit time, and so
  does a query of the wrong dimension. A training point with no coordinates or
  a NaN coordinate, and a query with a NaN or infinite one, raise `InvalidPoint`.
  A training point may have infinite coordinates; it is the farthest from every
  query.
- **Reals in tests.** Predictions are compared with a tolerance, never
  stringified — `Real.toString` differs between compilers.

## Build & test

```
make test        # MLton
make test-poly   # Poly/ML
make all-tests   # both
make example     # build + run examples/demo.sml
make clean
```

Both compilers run the same strict-TDD suite (70 assertions):

- **classification** on a clearly separable two-class dataset — queries near a
  cluster get that cluster's label, `k = 1` returns the exact nearest point's
  label, and the vote distribution is exposed via `classifyDist`;
- **deterministic tie-breaking** — even 1-1 and three-way vote splits resolve
  to the lexicographically smallest tied label, while a genuine majority is
  never overridden;
- **regression** — a constant target is recovered exactly, a linear target
  `f(x) = 2x` is recovered within tolerance, `k = 1` returns the nearest
  target, weighted vs unweighted means both behave sensibly (weighted leans
  toward the closer neighbor), and an exact match dominates the weighted mean;
- **layering** — `classify`/`predict` with `k = 1` agree with an independent
  brute-force nearest-neighbor scan, confirming the vendored `KdTree` search
  drives the aggregation.

## Vendoring

This library depends on
[`sml-kdtree`](https://github.com/sjqtentacles/sml-kdtree), whose sources are
vendored verbatim under `lib/github.com/sjqtentacles/sml-kdtree/`
(`kdtree.sig`, `kdtree.sml`, and a `kdtree.mlb`). `src/knn.mlb` references that
`kdtree.mlb` first, then `knn.sig`/`knn.sml`; the Poly/ML `use`-chain loads the
vendored signature and structure first, in dependency order. `sml.pkg` records
the dependency in its `require` block so `smlpkg sync` can refresh it.

## Example

`make example` fits a classifier on two planar clusters and a regressor on a
noiseless line, then predicts for a few queries (output is byte-identical under
MLton and Poly/ML):

```
=== sml-knn demo ==============================================

Built on the vendored sml-kdtree: it does the spatial search,
sml-knn aggregates the neighbor labels (vote) and targets (mean).

Classifier fitted on 8 labeled points (red cluster near origin, blue near (8,8)).

Classification (majority vote; ties -> lexicographically smaller label):
  query (0.5, 0.5)  k=3  -> red   [votes red:3]
  query (8.4, 8.1)  k=3  -> blue   [votes blue:3]
  query (2.0, 2.0)  k=1  -> red   [votes red:1]
  query (4.5, 4.5)  k=8  -> blue   [votes blue:4, red:4]

Regressor fitted on 11 points sampled from f(x) = 3x + 1.
Regression (k-NN mean vs inverse-distance weighted):
  query (3.4)  k=2  mean 11.5000   weighted 11.2000
  query (5.0)  k=3  mean 16.0000   weighted 16.0000
  query (7.5)  k=4  mean 23.5000   weighted 23.5000

===============================================================
```

### Poly/ML note

CI builds Poly/ML 5.9.1 from source rather than using the Ubuntu package
(Poly/ML 5.7.1), whose X86 code generator crashes (`asGenReg raised while
compiling`) on some code. See `.github/workflows/ci.yml`.

## License

MIT — see [LICENSE](LICENSE).
