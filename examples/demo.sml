(* demo.sml

   A tour of `sml-knn`: fit a k-NN classifier and a k-NN regressor on tiny
   labeled datasets, then predict for a few queries. sml-knn is the LABEL-
   AGGREGATION layer -- the nearest-neighbor SEARCH is delegated to the vendored
   `sml-kdtree`; this module only turns those neighbors into a majority vote
   (classification) or a (weighted) average (regression).

   The output is byte-identical across MLton and Poly/ML (fixed-decimal
   formatting, deterministic neighbor order and tie-breaks).

   Build and run with `make example`. *)

structure K = Knn

(* Real formatting that is byte-identical across compilers (fixed decimals;
   always includes a decimal point). *)
fun fmt k x = Real.fmt (StringCvt.FIX (SOME k)) x
fun line s = print (s ^ "\n")
fun ptStr p = "(" ^ String.concatWith ", " (List.map (fmt 1) p) ^ ")"

val () = line "=== sml-knn demo =============================================="
val () = line ""
val () = line "Built on the vendored sml-kdtree: it does the spatial search,"
val () = line "sml-knn aggregates the neighbor labels (vote) and targets (mean)."
val () = line ""

(* ---- classification: two clusters in the plane ---- *)
val trainC =
  [ ([0.0, 0.0], "red"),  ([1.0, 0.0], "red")
  , ([0.0, 1.0], "red"),  ([1.0, 1.0], "red")
  , ([8.0, 8.0], "blue"), ([9.0, 8.0], "blue")
  , ([8.0, 9.0], "blue"), ([9.0, 9.0], "blue") ]

val clf = K.fitClassifier trainC

val () = line ("Classifier fitted on " ^ Int.toString (K.sizeC clf)
               ^ " labeled points (red cluster near origin, blue near (8,8)).")
val () = line ""

fun showClassify (q, k) =
  let
    val lab = K.classify clf {k = k} q
    val dist = K.classifyDist clf {k = k} q
    val votes =
      String.concatWith ", "
        (List.map (fn (l, c) => l ^ ":" ^ Int.toString c) dist)
  in
    line ("  query " ^ ptStr q ^ "  k=" ^ Int.toString k
          ^ "  -> " ^ lab ^ "   [votes " ^ votes ^ "]")
  end

val () = line "Classification (majority vote; ties -> lexicographically smaller label):"
val () = showClassify ([0.5, 0.5], 3)
val () = showClassify ([8.4, 8.1], 3)
val () = showClassify ([2.0, 2.0], 1)
val () = showClassify ([4.5, 4.5], 8)
val () = line ""

(* ---- regression: a noiseless linear target f(x) = 3x + 1 ---- *)
val trainR =
  List.tabulate (11, fn i =>
    let val x = Real.fromInt i in ([x], 3.0 * x + 1.0) end)

val reg = K.fitRegressor trainR

val () = line ("Regressor fitted on " ^ Int.toString (K.sizeR reg)
               ^ " points sampled from f(x) = 3x + 1.")
val () = line "Regression (k-NN mean vs inverse-distance weighted):"

fun showPredict (q, k) =
  let
    val m = K.predict reg {k = k, weighted = false} q
    val w = K.predict reg {k = k, weighted = true} q
  in
    line ("  query " ^ ptStr q ^ "  k=" ^ Int.toString k
          ^ "  mean " ^ fmt 4 m ^ "   weighted " ^ fmt 4 w)
  end

val () = showPredict ([3.4], 2)
val () = showPredict ([5.0], 3)
val () = showPredict ([7.5], 4)
val () = line ""
val () = line "==============================================================="
