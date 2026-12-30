(* kdtree.sig

   Balanced k-d trees for points in R^k, with nearest-neighbour, k-nearest,
   axis-aligned box, and radius queries.

   Points are `real list`; every point in one tree must share the same
   dimension k (otherwise `Dim` is raised). Each point carries a caller payload
   of type 'a and an integer `idx` equal to its position in the input list, so
   query results can be pinned to exact index sets.

   The tree is built by repeated median splits on a rotating axis
   (depth mod k), with a total tie-breaking order on coordinates (then full
   point, then idx), so the structure -- and therefore every query result -- is
   fully deterministic and byte-identical under MLton and Poly/ML. There is no
   randomness anywhere in this library. *)

signature KDTREE =
sig
  type point = real list
  type 'a tree

  (* A stored point together with its payload and input index. *)
  type 'a entry = { idx : int, point : point, value : 'a }

  exception Empty
  exception Dim of string
  (* A NaN or infinite coordinate in a stored or query point, or a NaN radius or
     box corner. *)
  exception NonFinite of string

  (* ---- distances ---- *)
  (* `euclideanSq` overflows for differences above about 1.3e154 and underflows
     below about 1.5e~162; `euclidean` and the queries do not. *)
  val euclideanSq : point * point -> real
  val euclidean   : point * point -> real

  (* ---- construction ---- *)

  (* Build a balanced tree from (point, payload) pairs; `idx` is the position
     in the list (0-based). Raises `Empty` on [], `Dim` on ragged or
     zero-dimensional points, `NonFinite` on NaN or infinite coordinates. *)
  val fromList : (point * 'a) list -> 'a tree

  (* Build from bare points; the payload of each entry is its own `idx`. *)
  val fromPoints : point list -> int tree

  val isEmpty : 'a tree -> bool
  val size    : 'a tree -> int
  val dim     : 'a tree -> int               (* k; raises Empty if no points *)

  (* All entries in ascending `idx` order. *)
  val toList  : 'a tree -> 'a entry list

  (* ---- queries (a query point's dimension must equal the tree's k) ---- *)

  (* Nearest neighbour; NONE iff the tree is empty. Ties in distance break
     toward the smallest `idx`, matching a brute-force scan. *)
  val nearest : 'a tree -> point -> 'a entry option

  (* The k nearest entries, sorted ascending by (distance, idx). Returns fewer
     than k only when the tree holds fewer than k points; k <= 0 yields []. *)
  val knn : int -> 'a tree -> point -> 'a entry list

  (* All entries inside the inclusive axis-aligned box [lo, hi] (corner points
     of equal dimension), in ascending `idx` order. Raises `Dim` if lo[i] >
     hi[i] for some axis or on a dimension mismatch. Infinite corners are allowed. *)
  val inBox : point * point -> 'a tree -> 'a entry list

  (* All entries within (inclusive) Euclidean distance r of the query point,
     in ascending `idx` order: exactly those with euclidean (q, p) <= r, so none
     when r is negative. *)
  val withinRadius : real -> 'a tree -> point -> 'a entry list
end
