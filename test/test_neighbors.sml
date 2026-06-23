(* test_neighbors.sml -- confirms the LABEL-AGGREGATION layer is driven by the
   vendored `sml-kdtree` search and agrees with a brute-force nearest scan.

   sml-knn does not reimplement the spatial index: it calls `KdTree.knn` and
   aggregates. Here we (1) call the vendored search directly to show it is in
   scope in this build, and (2) check that `classify`/`predict` with k=1 agree
   with the brute-force nearest neighbor computed independently. *)

structure NeighborTests =
struct
  open Support
  structure K = Knn

  (* an irregular 2-D scatter so the nearest neighbor is non-trivial. *)
  val pts =
    [ ([0.0, 0.0], "a"), ([3.0, 1.0], "b"), ([1.0, 4.0], "c")
    , ([5.0, 5.0], "d"), ([2.0, 2.0], "e"), ([4.0, 0.0], "f") ]

  val clf = K.fitClassifier pts

  (* brute-force nearest label, independent of the k-d tree, with the same
     (distance, idx) tie-break the tree uses. *)
  fun bruteNearest q =
    let
      val withIdx =
        List.tabulate (List.length pts, fn i =>
          let val (p, lab) = List.nth (pts, i)
          in (KdTree.euclideanSq (q, p), i, lab) end)
      fun better ((d1, i1, _), (d2, i2, _)) =
        case Real.compare (d1, d2) of EQUAL => i1 < i2 | LESS => true | GREATER => false
      val best =
        List.foldl (fn (c, b) => if better (c, b) then c else b) (hd withIdx) (tl withIdx)
      val (_, _, lab) = best
    in lab end

  fun run () =
    let
      val () = Harness.section "neighbors: vendored KdTree search is in scope"
      val tree = KdTree.fromList pts
      val () = Harness.checkInt "KdTree.size = 6" (6, KdTree.size tree)
      val n1 = KdTree.knn 1 tree [2.1, 2.1]
      val () = Harness.checkInt "KdTree.knn 1 returns one entry" (1, List.length n1)
      val () = Harness.checkString "vendored nearest near (2,2) is e"
                 ("e", #value (hd n1))

      val () = Harness.section "neighbors: knn k=1 agrees with brute-force scan"
      val qs = [[2.1, 2.1], [4.5, 4.5], [0.5, 0.2], [3.1, 0.9], [1.0, 3.5]]
      val () =
        List.app
          (fn q =>
             Harness.checkString
               ("k=1 classify matches brute force at a query")
               (bruteNearest q, K.classify clf {k = 1} q))
          qs

      val () = Harness.section "neighbors: regression k=1 picks the nearest target"
      val rpts = List.tabulate (List.length pts, fn i =>
        let val (p, _) = List.nth (pts, i) in (p, Real.fromInt i) end)
      val reg = K.fitRegressor rpts
      (* nearest to (2.1,2.1) is point idx 4 (e) -> target 4.0. *)
      val () = checkApprox "k=1 regression target near (2,2) is 4.0"
                 (4.0, K.predict reg {k = 1, weighted = false} [2.1, 2.1])
    in
      ()
    end
end
