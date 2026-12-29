(* test_classify.sml -- majority-vote classification on a clearly separable
   two-class dataset.

   Two tight clusters far apart in R^2:
     class "red"  near the origin:   (0,0) (1,0) (0,1) (1,1)
     class "blue" near (10,10):      (10,10) (11,10) (10,11) (11,11)
   The clusters are ~13 apart but ~1 within, so any query sitting on a cluster
   is surrounded by that cluster's members and the vote is unambiguous. The
   neighbor SEARCH is the vendored `KdTree.knn`; this suite checks only the
   vote-aggregation layer on top of it. *)

structure ClassifyTests =
struct
  open Support
  structure K = Knn

  val data =
    [ ([0.0, 0.0], "red"),  ([1.0, 0.0], "red")
    , ([0.0, 1.0], "red"),  ([1.0, 1.0], "red")
    , ([10.0, 10.0], "blue"), ([11.0, 10.0], "blue")
    , ([10.0, 11.0], "blue"), ([11.0, 11.0], "blue") ]

  val clf = K.fitClassifier data

  fun run () =
    let
      val () = Harness.section "classify: model carries every training point"
      val () = Harness.checkInt "sizeC = 8" (8, K.sizeC clf)

      val () = Harness.section "classify: queries near a cluster get that class"
      val () = Harness.checkString "near origin -> red (k=3)"
                 ("red", K.classify clf {k = 3} [0.2, 0.2])
      val () = Harness.checkString "near (10,10) -> blue (k=3)"
                 ("blue", K.classify clf {k = 3} [10.3, 9.8])
      val () = Harness.checkString "near origin -> red (k=5)"
                 ("red", K.classify clf {k = 5} [0.5, 0.5])
      val () = Harness.checkString "near (10,10) -> blue (k=5)"
                 ("blue", K.classify clf {k = 5} [10.5, 10.5])

      val () = Harness.section "classify: k=1 returns the exact nearest label"
      (* a query exactly on a red point must return red; on a blue point blue. *)
      val () = Harness.checkString "k=1 on a red point" ("red", K.classify clf {k = 1} [1.0, 1.0])
      val () = Harness.checkString "k=1 on a blue point" ("blue", K.classify clf {k = 1} [10.0, 10.0])
      val () = Harness.checkString "k=1 just outside a red point"
                 ("red", K.classify clf {k = 1} [~0.1, ~0.1])

      val () = Harness.section "classify: vote distribution"
      (* near the origin with k=4 every neighbor is red: one entry, count 4. *)
      val dist = K.classifyDist clf {k = 4} [0.5, 0.5]
      val () = Harness.checkInt "one label present" (1, List.length dist)
      val () = Harness.checkString "winning label is red" ("red", #1 (hd dist))
      val () = Harness.checkInt "red got 4 votes" (4, #2 (hd dist))

      (* k=8 sees the whole set: 4 red and 4 blue; head is the winner that
         classify returns (tie -> lexicographically smaller label = blue). *)
      val dist8 = K.classifyDist clf {k = 8} [0.5, 0.5]
      val () = Harness.checkInt "two labels present at k=8" (2, List.length dist8)
      val () = Harness.checkString "k=8 tie winner is blue (lexicographic)"
                 ("blue", K.classify clf {k = 8} [0.5, 0.5])

      val () = Harness.section "classify: empty model and degenerate k"
      val empty = K.fitClassifier []
      val () = Harness.checkInt "empty sizeC = 0" (0, K.sizeC empty)
      val () = Harness.checkRaises "classify on empty model raises"
                 (fn () => K.classify empty {k = 1} [0.0, 0.0])
      val () = Harness.checkRaises "classify k=0 raises (no votes)"
                 (fn () => K.classify clf {k = 0} [0.0, 0.0])
      val () = checkEmpty "classifyDist k=0 raises Empty"
                 (fn () => K.classifyDist clf {k = 0} [0.0, 0.0])
      val () = checkEmpty "classifyDist k=-1 raises Empty"
                 (fn () => K.classifyDist clf {k = ~1} [0.0, 0.0])
      val () = checkEmpty "classifyDist on empty model raises Empty"
                 (fn () => K.classifyDist empty {k = 1} [0.0, 0.0])

      val () = Harness.section "classify: README quick start"
      val quick = K.fitClassifier
        [ ([0.0, 0.0], "red"),  ([1.0, 1.0], "red")
        , ([8.0, 8.0], "blue"), ([9.0, 9.0], "blue") ]
      val () = Harness.check "classifyDist k=3 is red:2, blue:1"
                 (K.classifyDist quick {k = 3} [0.5, 0.5] = [("red", 2), ("blue", 1)])

      val () = Harness.section "classify: malformed points"
      val nan = 0.0 / 0.0
      val line2 = K.fitClassifier [([0.0], "a"), ([1.0], "b")]
      val line3 = K.fitClassifier [([0.0], "a"), ([1.0], "b"), ([2.0], "c")]
      val () = checkInvalid "fit zero-dimensional point"
                 (fn () => K.fitClassifier [([], "a")])
      val () = checkInvalid "fit NaN" (fn () => K.fitClassifier [([nan], "a"), ([0.0], "b")])
      val inf = K.fitClassifier
        [ ([Real.posInf], "far"), ([0.0], "a"), ([Real.negInf], "far"), ([5.0], "b") ]
      val () = Harness.check "infinite training points are the farthest"
                 (K.classifyDist inf {k = 2} [1.0] = [("a", 1), ("b", 1)]
                  andalso K.classify inf {k = 1} [4.0] = "b"
                  andalso K.classifyDist inf {k = 4} [1.0]
                          = [("far", 2), ("a", 1), ("b", 1)])
      val () = Harness.checkInt "infinite training points are counted" (4, K.sizeC inf)
      val onlyInf = K.fitClassifier [([Real.posInf], "z"), ([Real.negInf], "y")]
      val () = Harness.check "infinite training points tie in input order"
                 (K.classify onlyInf {k = 1} [0.0] = "z"
                  andalso K.classifyDist onlyInf {k = 9} [0.0] = [("y", 1), ("z", 1)])
      val () = checkDim "query of the wrong dimension, infinite points only"
                 (fn () => K.classify onlyInf {k = 1} [0.0, 0.0])
      val () = checkDim "ragged training points, one infinite"
                 (fn () => K.fitClassifier [([0.0], "a"), ([0.0, Real.posInf], "b")])
      val () = checkInvalid "NaN query, 2 points" (fn () => K.classify line2 {k = 1} [nan])
      val () = checkInvalid "NaN query, 3 points" (fn () => K.classify line3 {k = 1} [nan])
      val () = checkInvalid "infinite query"
                 (fn () => K.classifyDist line2 {k = 1} [Real.negInf])
      val () = checkDim "query of the wrong dimension"
                 (fn () => K.classify line2 {k = 1} [0.0, 0.0])
      val () = checkDim "query without coordinates" (fn () => K.classify line2 {k = 1} [])
      val () = checkDim "ragged training points"
                 (fn () => K.fitClassifier [([0.0], "a"), ([0.0, 1.0], "b")])
    in
      ()
    end
end
