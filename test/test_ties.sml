(* test_ties.sml -- deterministic tie-breaking in the majority vote.

   The documented rule is: when two or more labels share the maximum vote
   count, the LEXICOGRAPHICALLY SMALLEST label wins (`String.compare`), independ
   of insertion order and of the neighbors' distances. We build datasets whose
   votes split evenly and assert the lexicographic winner.

   To make the vote genuinely even we place training points equidistant from
   the query, so the vendored `KdTree.knn` returns one of each competing label.
   Distances are equal by construction; the labels are added out of alphabetical
   order to prove the tie-break depends on the label text, not on insertion. *)

structure TieTests =
struct
  open Support
  structure K = Knn

  (* "zeta" at (0,0) and "alpha" at (2,0); the query (1,0) is exactly distance 1
     from both. "zeta" is inserted first to show insertion order is irrelevant. *)
  val two = K.fitClassifier [ ([0.0, 0.0], "zeta"), ([2.0, 0.0], "alpha") ]

  (* three labels equidistant on a circle of radius 1 around the origin; the
     query is the origin, so all three are at distance 1 (approximately, via
     real coordinates). Added in non-alphabetic order. *)
  val three =
    K.fitClassifier
      [ ([1.0, 0.0], "gamma")
      , ([~1.0, 0.0], "beta")
      , ([0.0, 1.0], "delta") ]

  fun run () =
    let
      val () = Harness.section "ties: even 1-1 split -> lexicographically smaller label"
      val () = Harness.checkString "k=2 tie -> alpha (not zeta)"
                 ("alpha", K.classify two {k = 2} [1.0, 0.0])
      (* the distribution head is the winner; both labels have one vote. *)
      val dist = K.classifyDist two {k = 2} [1.0, 0.0]
      val () = Harness.checkInt "two distinct labels in the tie" (2, List.length dist)
      val () = Harness.checkStringList "dist ordered alpha then zeta"
                 (["alpha", "zeta"], List.map #1 dist)
      val () = Harness.checkInt "each label has one vote (head)" (1, #2 (hd dist))

      val () = Harness.section "ties: three-way split -> smallest of the tied labels"
      val () = Harness.checkString "k=3 three-way tie -> beta"
                 ("beta", K.classify three {k = 3} [0.0, 0.0])
      val dist3 = K.classifyDist three {k = 3} [0.0, 0.0]
      val () = Harness.checkStringList "dist ordered beta,delta,gamma"
                 (["beta", "delta", "gamma"], List.map #1 dist3)

      val () = Harness.section "ties: a clear majority is not overridden by the rule"
      (* two "yellow" and one "amber": yellow wins on count despite amber being
         lexicographically smaller. *)
      val maj =
        K.fitClassifier
          [ ([0.0, 0.0], "yellow"), ([0.1, 0.0], "yellow"), ([0.2, 0.0], "amber") ]
      val () = Harness.checkString "count beats lexicographic order"
                 ("yellow", K.classify maj {k = 3} [0.0, 0.0])
    in
      ()
    end
end
