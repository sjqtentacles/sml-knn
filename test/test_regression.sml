(* test_regression.sml -- k-NN regression as (weighted) averaging over the
   neighbors that the vendored `KdTree.knn` returns.

   Two known target functions on the line:
     constant:  f(x) = 5.0  at x in {0,1,2,3,4}  -> any neighbor average is 5.0
     linear:    f(x) = 2x   at x in {0,1,...,10} -> the local average recovers
                2x near interior query points within a small tolerance.
   Reals are compared with a tolerance (`approx` / `approxTol`), never
   stringified, so the suite is byte-identical under MLton and Poly/ML. *)

structure RegressionTests =
struct
  open Support
  structure K = Knn

  (* constant target: every point maps to 5.0 *)
  val constReg =
    K.fitRegressor (List.tabulate (5, fn i => ([Real.fromInt i], 5.0)))

  (* linear target f(x) = 2x on x = 0..10 (1-D points) *)
  val linReg =
    K.fitRegressor (List.tabulate (11, fn i => ([Real.fromInt i], 2.0 * Real.fromInt i)))

  fun run () =
    let
      val () = Harness.section "regression: model carries every training point"
      val () = Harness.checkInt "sizeR constant = 5" (5, K.sizeR constReg)
      val () = Harness.checkInt "sizeR linear = 11" (11, K.sizeR linReg)

      val () = Harness.section "regression: constant function recovers exactly"
      val () = checkApprox "k=1 -> 5.0" (5.0, K.predict constReg {k = 1, weighted = false} [2.0])
      val () = checkApprox "k=3 mean -> 5.0" (5.0, K.predict constReg {k = 3, weighted = false} [2.0])
      val () = checkApprox "k=3 weighted -> 5.0"
                 (5.0, K.predict constReg {k = 3, weighted = true} [1.7])
      val () = checkApprox "k=5 (all) -> 5.0" (5.0, K.predict constReg {k = 5, weighted = false} [10.0])

      val () = Harness.section "regression: k=1 returns the exact nearest target"
      (* query 3.1 is closest to x=3 (f=6.0). *)
      val () = checkApprox "k=1 nearest target at x=3 is 6.0"
                 (6.0, K.predict linReg {k = 1, weighted = false} [3.1])
      (* query exactly on x=7 returns f(7)=14.0 for any k under exact-match. *)
      val () = checkApprox "k=1 exactly on x=7 is 14.0"
                 (14.0, K.predict linReg {k = 1, weighted = false} [7.0])

      val () = Harness.section "regression: linear function recovered within tolerance"
      (* query 5.0 sits on a training point; symmetric neighbors average to 2x. *)
      val () = checkApproxTol 1E~9 "k=3 mean at x=5 -> 10.0"
                 (10.0, K.predict linReg {k = 3, weighted = false} [5.0])
      (* an off-grid interior query: neighbors 4(8),5(10),6(12) -> mean 10.0 ~ 2*5. *)
      val () = checkApproxTol 0.5 "k=3 mean near x=5.1 ~ 2x"
                 (2.0 * 5.1, K.predict linReg {k = 3, weighted = false} [5.1])
      (* a larger neighborhood still tracks the line near the middle. *)
      val () = checkApproxTol 1E~9 "k=5 symmetric mean at x=5 -> 10.0"
                 (10.0, K.predict linReg {k = 5, weighted = false} [5.0])

      val () = Harness.section "regression: weighted vs unweighted both sensible"
      (* query 3.4: nearest is x=3 (f=6), then x=4 (f=8). Unweighted k=2 = 7.0;
         weighted leans toward the closer x=3, so it is strictly below 7.0 but
         still above f(3)=6.0. *)
      val un = K.predict linReg {k = 2, weighted = false} [3.4]
      val wt = K.predict linReg {k = 2, weighted = true} [3.4]
      val () = checkApprox "unweighted k=2 at 3.4 -> 7.0" (7.0, un)
      val () = Harness.check "weighted pulled toward nearer point (< unweighted)" (wt < un)
      val () = Harness.check "weighted still above nearest target 6.0" (wt > 6.0)
      (* both predictions land inside the bracket of the two neighbor targets. *)
      val () = Harness.check "weighted within neighbor target bracket"
                 (wt >= 6.0 andalso wt <= 8.0)

      val () = Harness.section "regression: weighted exact match dominates"
      (* query exactly on x=4 (f=8). With k=3 the neighbors are 3,4,5; the exact
         match at x=4 dominates the inverse-distance mean -> exactly 8.0. *)
      val () = checkApprox "weighted exact match -> 8.0"
                 (8.0, K.predict linReg {k = 3, weighted = true} [4.0])

      val () = Harness.section "regression: empty model and degenerate k"
      val empty = K.fitRegressor []
      val () = Harness.checkInt "empty sizeR = 0" (0, K.sizeR empty)
      val () = Harness.checkRaises "predict on empty model raises"
                 (fn () => K.predict empty {k = 1, weighted = false} [0.0])
      val () = Harness.checkRaises "predict k=0 raises (no neighbors)"
                 (fn () => K.predict linReg {k = 0, weighted = false} [0.0])
      val () = checkInvalid "fit NaN point"
                 (fn () => K.fitRegressor [([0.0 / 0.0], 1.0), ([0.0], 2.0)])
      val () = checkInvalid "NaN query"
                 (fn () => K.predict linReg {k = 1, weighted = true} [0.0 / 0.0])

      val () = Harness.section "regression: distances that overflow"
      val far = K.fitRegressor [([0.0], 1.0), ([1.0], 3.0)]
      val () = checkApprox "weighted falls back to the plain mean"
                 (2.0, K.predict far {k = 2, weighted = true} [1E200])
      val () = checkApprox "unweighted agrees"
                 (2.0, K.predict far {k = 2, weighted = false} [1E200])
      val atInf = K.fitRegressor [([Real.posInf], 1.0), ([Real.negInf], 3.0)]
      val () = checkApprox "infinite training points only"
                 (2.0, K.predict atInf {k = 2, weighted = true} [0.0])
      (* one finite distance among infinite ones still takes all the weight *)
      val mixed = K.fitRegressor [([0.0], 1.0), ([1E200], 3.0)]
      val () = checkApprox "finite neighbour outweighs an infinite one"
                 (1.0, K.predict mixed {k = 2, weighted = true} [2.0])
    in
      ()
    end
end
