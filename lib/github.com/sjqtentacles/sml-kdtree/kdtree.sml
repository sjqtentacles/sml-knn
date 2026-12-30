(* kdtree.sml

   Implementation of KDTREE. Deterministic throughout: builds by median split
   under a total order on coordinates, and all queries break ties toward the
   smallest input index so they agree with a brute-force scan. *)

structure KdTree :> KDTREE =
struct
  type point = real list

  type 'a entry = { idx : int, point : point, value : 'a }

  datatype 'a node =
      Leaf
    | Node of { axis : int, entry : 'a entry, left : 'a node, right : 'a node }

  type 'a tree = { k : int, n : int, root : 'a node }

  exception Empty
  exception Dim of string
  exception NonFinite of string

  (* ---- distances ---- *)

  fun euclideanSq (a, b) =
    let
      fun loop ([], [], acc) = acc
        | loop (x :: xs, y :: ys, acc) =
            let val d = x - y in loop (xs, ys, acc + d * d) end
        | loop _ = raise Dim "euclideanSq: dimension mismatch"
    in
      loop (a, b, 0.0)
    end

  (* Outside [tiny, posInf) a squared distance has lost its precision to
     underflow or overflow, and the distance is computed by `norm` instead. *)
  val tiny = 1E~290

  (* The distance between scale * a and scale * b, without squaring anything
     larger than 1.0. *)
  fun norm scale (a, b) =
    let
      val ds = ListPair.map (fn (x, y) => Real.abs (x * scale - y * scale)) (a, b)
      val m = List.foldl Real.max 0.0 ds
    in
      if m > 0.0 andalso Real.isFinite m
      then m * Math.sqrt (List.foldl (fn (d, s) => s + (d / m) * (d / m)) 0.0 ds)
      else m
    end

  (* Scaling huge coordinates down keeps their differences finite. *)
  val shrink = 1.0 / 1024.0

  fun euclidean (a, b) =
    let val d2 = euclideanSq (a, b)
    in
      if d2 < tiny then norm 1.0 (a, b)
      else if Real.== (d2, Real.posInf) then norm shrink (a, b) / shrink
      else Math.sqrt d2
    end

  fun coord (p, axis) = List.nth (p, axis)

  (* ---- a stable merge sort over a caller comparator ---- *)
  fun sortBy cmp xs =
    let
      fun merge ([], ys) = ys
        | merge (xs, []) = xs
        | merge (x :: xs, y :: ys) =
            (case cmp (x, y) of
               GREATER => y :: merge (x :: xs, ys)
             | _       => x :: merge (xs, y :: ys))  (* stable: keep x on EQUAL *)
      fun split (x :: y :: rest) =
            let val (a, b) = split rest in (x :: a, y :: b) end
        | split rest = (rest, [])
      fun msort [] = []
        | msort [x] = [x]
        | msort xs =
            let val (a, b) = split xs
            in merge (msort a, msort b) end
    in
      msort xs
    end

  (* total order on entries: by coordinate at `axis`, then full point
     lexicographically, then idx. *)
  fun lexPoint ([], []) = EQUAL
    | lexPoint (x :: xs, y :: ys) =
        (case Real.compare (x, y) of EQUAL => lexPoint (xs, ys) | o' => o')
    | lexPoint _ = EQUAL

  fun entryCmp axis (e1 : 'a entry, e2 : 'a entry) =
    case Real.compare (coord (#point e1, axis), coord (#point e2, axis)) of
      EQUAL =>
        (case lexPoint (#point e1, #point e2) of
           EQUAL => Int.compare (#idx e1, #idx e2)
         | o' => o')
    | o' => o'

  (* ---- construction ---- *)

  fun checkDims entries =
    case entries of
      [] => raise Empty
    | (e0 :: _) =>
        let
          val k = List.length (#point e0)
          val () =
            if k > 0 then ()
            else raise Dim "points must have at least one coordinate"
          val () =
            List.app
              (fn e => if List.length (#point e) = k then ()
                       else raise Dim "points have differing dimensions")
              entries
          val () =
            List.app
              (fn e => if List.all Real.isFinite (#point e) then ()
                       else raise NonFinite "point coordinates must be finite")
              entries
        in k end

  fun buildNode (entries, depth, k) =
    case entries of
      [] => Leaf
    | _ =>
        let
          val axis = depth mod k
          val sorted = sortBy (entryCmp axis) entries
          val m = List.length sorted div 2
          val arr = Vector.fromList sorted
          val medEntry = Vector.sub (arr, m)
          val leftEntries = List.take (sorted, m)
          val rightEntries = List.drop (sorted, m + 1)
        in
          Node { axis = axis
               , entry = medEntry
               , left = buildNode (leftEntries, depth + 1, k)
               , right = buildNode (rightEntries, depth + 1, k) }
        end

  fun fromList pairs =
    let
      val entries =
        List.rev
          (#2 (List.foldl
                 (fn ((p, v), (i, acc)) =>
                    (i + 1, { idx = i, point = p, value = v } :: acc))
                 (0, []) pairs))
      val k = checkDims entries
    in
      { k = k, n = List.length entries, root = buildNode (entries, 0, k) }
    end

  (* fromPoints assigns each entry's value to its own idx. *)
  fun fromPoints pts =
    let
      val entries =
        List.rev
          (#2 (List.foldl
                 (fn (p, (i, acc)) =>
                    (i + 1, { idx = i, point = p, value = i } :: acc))
                 (0, []) pts))
      val k = checkDims entries
    in
      { k = k, n = List.length entries, root = buildNode (entries, 0, k) }
    end

  fun isEmpty ({ n, ... } : 'a tree) = n = 0
  fun size ({ n, ... } : 'a tree) = n
  fun dim ({ n, k, ... } : 'a tree) = if n = 0 then raise Empty else k

  fun toList ({ root, ... } : 'a tree) =
    let
      fun walk (Leaf, acc) = acc
        | walk (Node { entry, left, right, ... }, acc) =
            walk (left, entry :: walk (right, acc))
    in
      sortBy (fn (a, b) => Int.compare (#idx a, #idx b)) (walk (root, []))
    end

  (* ---- candidate ordering for NN / kNN ---- *)
  (* a candidate is (squaredDistance, entry); "better" = nearer, ties to idx.
     Two squared distances that both underflowed or both overflowed say nothing
     about the order, so those candidates are measured again from the query q. *)
  fun candCmp q ((d1, e1 : 'a entry), (d2, e2 : 'a entry)) =
    let
      fun again scale =
        Real.compare (norm scale (q, #point e1), norm scale (q, #point e2))
      val byDistance =
        if d1 < tiny andalso d2 < tiny then again 1.0
        else if Real.== (d1, Real.posInf) andalso Real.== (d2, Real.posInf)
        then again shrink
        else Real.compare (d1, d2)
    in
      case byDistance of
        EQUAL => Int.compare (#idx e1, #idx e2)
      | o' => o'
    end

  (* Can a point beyond a splitting plane `diff` away be as near as squared
     distance d2? (<= so equal-distance ties are found.) *)
  fun reaches (diff, d2) =
    let val dd = diff * diff in dd <= d2 orelse dd < tiny end

  fun checkQuery (tree : 'a tree, q) =
    if List.length q <> #k tree then
      raise Dim "query point dimension mismatch"
    else if not (List.all Real.isFinite q) then
      raise NonFinite "query coordinates must be finite"
    else ()

  (* ---- nearest neighbour ---- *)
  fun nearest (tree as { root, n, ... } : 'a tree) q =
    if n = 0 then NONE
    else
      let
        val () = checkQuery (tree, q)
        fun consider (best, cand) =
          case best of
            NONE => SOME cand
          | SOME b => if candCmp q (cand, b) = LESS then SOME cand else best
        fun go (Leaf, best) = best
          | go (Node { axis, entry, left, right }, best) =
              let
                val d2 = euclideanSq (q, #point entry)
                val best1 = consider (best, (d2, entry))
                val diff = coord (q, axis) - coord (#point entry, axis)
                val (near, far) = if diff <= 0.0 then (left, right)
                                  else (right, left)
                val best2 = go (near, best1)
                val bestD2 =
                  case best2 of SOME (bd, _) => bd | NONE => Real.posInf
                (* search the far side when the splitting plane is within the
                   current best radius. *)
                val best3 =
                  if reaches (diff, bestD2) then go (far, best2) else best2
              in
                best3
              end
      in
        case go (root, NONE) of
          NONE => NONE
        | SOME (_, e) => SOME e
      end

  (* ---- k nearest neighbours ---- *)
  (* keep a list sorted ascending by candCmp, capped at k. *)
  fun knn k (tree as { root, ... } : 'a tree) q =
    if k <= 0 then []
    else
      let
        val () = checkQuery (tree, q)
        fun insert (cand, acc) =
          let
            fun ins [] = [cand]
              | ins (x :: xs) =
                  if candCmp q (cand, x) = LESS then cand :: x :: xs
                  else x :: ins xs
            val merged = ins acc
          in
            if List.length merged > k then List.take (merged, k) else merged
          end
        fun worstD2 acc =
          if List.length acc < k then Real.posInf
          else #1 (List.last acc)
        fun go (Leaf, acc) = acc
          | go (Node { axis, entry, left, right }, acc) =
              let
                val d2 = euclideanSq (q, #point entry)
                val acc1 = insert ((d2, entry), acc)
                val diff = coord (q, axis) - coord (#point entry, axis)
                val (near, far) = if diff <= 0.0 then (left, right)
                                  else (right, left)
                val acc2 = go (near, acc1)
                val acc3 =
                  if reaches (diff, worstD2 acc2) then go (far, acc2) else acc2
              in
                acc3
              end
        val result = go (root, [])
      in
        List.map (fn (_, e) => e) result
      end

  (* ---- axis-aligned box query ---- *)
  fun inBox (lo, hi) (tree as { root, k, n, ... } : 'a tree) =
    if n = 0 then []
    else
      let
        val () =
          if List.length lo = k andalso List.length hi = k then ()
          else raise Dim "box corner dimension mismatch"
        val () =
          if List.exists Real.isNan lo orelse List.exists Real.isNan hi
          then raise NonFinite "box corners must not be NaN" else ()
        val () =
          if ListPair.all (fn (l, h) => l <= h) (lo, hi) then ()
          else raise Dim "box lo must not exceed hi on any axis"
        fun inside p =
          ListPair.all (fn (x, (l, h)) => l <= x andalso x <= h)
                       (p, ListPair.zip (lo, hi))
        fun go (Leaf, acc) = acc
          | go (Node { axis, entry, left, right }, acc) =
              let
                val c = coord (#point entry, axis)
                val loA = coord (lo, axis)
                val hiA = coord (hi, axis)
                val acc1 = if inside (#point entry) then entry :: acc else acc
                (* prune: only descend where the box can reach *)
                val acc2 = if loA <= c then go (left, acc1) else acc1
                val acc3 = if c <= hiA then go (right, acc2) else acc2
              in
                acc3
              end
      in
        sortBy (fn (a, b) => Int.compare (#idx a, #idx b)) (go (root, []))
      end

  (* ---- radius query ---- *)
  fun withinRadius r (tree as { root, n, ... } : 'a tree) q =
    if n = 0 then []
    else
      let
        val () = checkQuery (tree, q)
        val () = if Real.isNan r then raise NonFinite "radius is NaN" else ()
        fun go (Leaf, acc) = acc
          | go (Node { axis, entry, left, right }, acc) =
              let
                val acc1 = if euclidean (q, #point entry) <= r
                           then entry :: acc else acc
                val diff = coord (q, axis) - coord (#point entry, axis)
                val (near, far) = if diff <= 0.0 then (left, right)
                                  else (right, left)
                val acc2 = go (near, acc1)
                val acc3 = if Real.abs diff <= r then go (far, acc2) else acc2
              in
                acc3
              end
      in
        sortBy (fn (a, b) => Int.compare (#idx a, #idx b)) (go (root, []))
      end
end
