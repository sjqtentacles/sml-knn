(* knn.sml

   Implementation of KNN. This is the LABEL-AGGREGATION layer only: the spatial
   nearest-neighbor search is delegated to the vendored `KdTree.knn`, and the
   work here is purely turning the returned neighbor entries into a prediction
   (majority vote / averaging). All of it is deterministic and identical under
   MLton and Poly/ML, inheriting the k-d tree's deterministic (distance, idx)
   neighbor ordering. *)

structure Knn :> KNN =
struct
  type point = real list

  (* A model wraps the vendored k-d tree (which owns the spatial index) whose
     entry payloads carry the labels / targets. `NONE` is the empty model: a fit
     from [] that defers `Empty` to query time. The aggregation lives here. *)
  type classifier = string KdTree.tree option
  type regressor  = real KdTree.tree option

  exception Empty
  exception InvalidPoint of string

  (* NaN has no order, and a point without coordinates has no axis to split on.
     An infinite training coordinate is fine: it is ordered, and infinitely far
     from any finite query. An infinite query is not: it is equally far from
     every finite point, and subtracting equal infinities gives NaN. *)
  fun checkTraining [] = raise InvalidPoint "point has no coordinates"
    | checkTraining p =
        if List.exists Real.isNan p then raise InvalidPoint "coordinate is NaN"
        else ()

  fun checkQuery q =
    if List.all Real.isFinite q then ()
    else raise InvalidPoint "query coordinate is not finite"

  (* A simple stable insertion sort over a caller comparator. We avoid
     `ListMergeSort` (not in the portable Basis) and keep ties in input order so
     ordering is fully deterministic across compilers. *)
  fun sortBy cmp xs =
    let
      fun insert (x, []) = [x]
        | insert (x, y :: ys) =
            (case cmp (x, y) of
               GREATER => y :: insert (x, ys)
             | _       => x :: y :: ys)  (* stable: keep x before y on EQUAL *)
    in
      List.foldr insert [] xs
    end

  fun neighbors (NONE, _, _) = raise Empty
    | neighbors (SOME tree, k, q) =
        if k <= 0 then raise Empty
        else (checkQuery q; KdTree.knn k tree q)

  fun fit [] = NONE
    | fit pairs =
        (List.app (fn (p, _) => checkTraining p) pairs; SOME (KdTree.fromList pairs))

  (* ---- classification ---- *)

  fun fitClassifier pairs = fit pairs

  fun sizeC NONE = 0
    | sizeC (SOME tree) = KdTree.size tree

  (* Count votes per label over the neighbor entries (already in ascending
     (distance, idx) order), preserving first-seen order for stability. *)
  fun tally entries =
    let
      fun bump (lab, []) = [(lab, 1)]
        | bump (lab, (l, c) :: rest) =
            if l = lab then (l, c + 1) :: rest
            else (l, c) :: bump (lab, rest)
      fun go ([], acc) = acc
        | go (e :: es, acc) = go (es, bump (#value e, acc))
    in
      go (entries, [])
    end

  (* higher count first; ties broken by lexicographically smaller label. *)
  fun voteCmp ((l1, c1), (l2, c2)) =
    case Int.compare (c2, c1) of
      EQUAL => String.compare (l1, l2)
    | o' => o'

  fun classifyDist model {k = k} q = sortBy voteCmp (tally (neighbors (model, k, q)))

  fun classify model {k = k} q =
    case classifyDist model {k = k} q of
      [] => raise Empty   (* unreachable: `neighbors` never returns [] *)
    | (lab, _) :: _ => lab

  (* ---- regression ---- *)

  fun fitRegressor pairs = fit pairs

  fun sizeR NONE = 0
    | sizeR (SOME tree) = KdTree.size tree

  fun predict model {k = k, weighted = weighted} q =
    case neighbors (model, k, q) of
      [] => raise Empty   (* unreachable: `neighbors` never returns [] *)
    | ns =>
        let
          fun mean () =
            List.foldl (fn (e, acc) => acc + #value e) 0.0 ns
            / Real.fromInt (List.length ns)
        in
          if not weighted then mean ()
          else
          let
            (* inverse-distance weights; exact matches (distance 0) dominate. *)
            val withDist =
              List.map (fn e => (KdTree.euclidean (q, #point e), #value e)) ns
            val exact = List.filter (fn (d, _) => Real.== (d, 0.0)) withDist
          in
            case exact of
              _ :: _ =>
                let
                  val s = List.foldl (fn ((_, v), a) => a + v) 0.0 exact
                in
                  s / Real.fromInt (List.length exact)
                end
            | [] =>
                let
                  val (num, den) =
                    List.foldl
                      (fn ((d, v), (n, dn)) =>
                         let val w = 1.0 / d in (n + w * v, dn + w) end)
                      (0.0, 0.0) withDist
                in
                  (* every distance is infinite: all weights are 0 *)
                  if den > 0.0 then num / den else mean ()
                end
          end
        end
end
