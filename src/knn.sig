(* knn.sig

   k-Nearest-Neighbors CLASSIFICATION and REGRESSION in pure Standard ML,
   layered on top of the vendored `sml-kdtree` library. This module is purely
   the LABEL-AGGREGATION layer: the spatial nearest-neighbor SEARCH is done by
   `sml-kdtree` (a balanced k-d tree with a deterministic `knn` query), and
   `Knn` only turns the neighbors that search returns into a prediction --
   majority vote for classification and (optionally inverse-distance weighted)
   averaging for regression. It does NOT reimplement any spatial index.

   A model is fitted from a labeled dataset: a list of (point, label) pairs,
   where a point is a `real list` (every point in one model must share the same
   dimension k -- the vendored `KdTree` raises `Dim` otherwise). Classification
   labels are `string`s; regression targets are `real`s.

   Everything is threaded through the deterministic `KdTree`, so this module is
   deterministic and behaves identically under MLton and Poly/ML: the same
   training set and the same query always produce the same prediction across
   runs, machines, and compilers. There is no FFI, no wall-clock, no ambient
   randomness, and no threads.

   Conventions:
     - The neighbor SEARCH (`KdTree.knn k`) returns the k nearest training
       entries sorted ascending by (distance, input index); `Knn` consumes that
       order directly, so its tie-breaks inherit the k-d tree's deterministic
       order.
     - Classification tie-break: when two or more labels receive the maximum
       vote count, the LEXICOGRAPHICALLY SMALLEST label wins (`String.compare`).
       This is independent of insertion order and of the neighbors' distances,
       so it is total and reproducible. `classifyDist` exposes the full vote
       distribution so callers can inspect ties themselves.
     - Regression: `predict` returns the mean of the neighbors' targets, or, if
       `weighted = true`, the inverse-distance-weighted mean (weight = 1/dist).
       If a neighbor coincides exactly with the query (distance 0) under the
       weighted scheme, that exact match dominates: the prediction is the mean
       of the zero-distance neighbors' targets.
     - All regression outputs are `real`; callers comparing them in tests must
       use a tolerance, never string or structural equality on reals. *)

signature KNN =
sig
  (* A point in R^k. *)
  type point = real list

  (* A fitted classifier (string labels) and regressor (real targets). *)
  type classifier
  type regressor

  (* Raised by `classify`/`classifyDist`/`predict` when there is nothing to vote
     on or average: the model holds no training points, or `k <= 0`. *)
  exception Empty

  (* Raised when fitting a point that has no coordinates or has a NaN
     coordinate, and when querying a point with a NaN or infinite coordinate.
     An infinite coordinate in a training point is accepted: that point is
     infinitely far from every query. *)
  exception InvalidPoint of string

  (* A query on a non-empty model whose dimension differs from the training
     points' raises `KdTree.Dim`. *)

  (* ---- classification ---- *)

  (* Fit a classifier from labeled points. Raises `KdTree.Dim` on ragged
     points, `InvalidPoint` as above, and `Empty` only later (at query time) if
     the list was []. *)
  val fitClassifier : (point * string) list -> classifier

  (* Number of training points in the model. *)
  val sizeC : classifier -> int

  (* `classify c {k} q` predicts the label of `q` by majority vote over its
     `k` nearest training neighbors (via `KdTree.knn`). Ties in the vote count
     break toward the lexicographically smallest label. Raises `Empty` if the
     classifier has no training points or `k <= 0`. *)
  val classify : classifier -> {k : int} -> point -> string

  (* `classifyDist c {k} q` is the vote distribution behind `classify`: each
     distinct label among the `k` nearest neighbors paired with its vote count,
     sorted by count descending then label ascending (the head is the winner
     that `classify` returns). Raises like `classify`. *)
  val classifyDist : classifier -> {k : int} -> point -> (string * int) list

  (* ---- regression ---- *)

  (* Fit a regressor from points paired with real targets. Raises like
     `fitClassifier`. *)
  val fitRegressor : (point * real) list -> regressor

  (* Number of training points in the model. *)
  val sizeR : regressor -> int

  (* `predict r {k, weighted} q` predicts a real value for `q` from its `k`
     nearest training neighbors (via `KdTree.knn`): the plain mean of their
     targets when `weighted = false`, or the inverse-distance-weighted mean
     (weight = 1 / euclidean-distance) when `weighted = true`. Exact matches
     (distance 0) dominate the weighted mean. If every distance is infinite
     the weights carry no information and the plain mean is returned.
     Raises `Empty` if the regressor has no training points or `k <= 0`. *)
  val predict : regressor -> {k : int, weighted : bool} -> point -> real
end
