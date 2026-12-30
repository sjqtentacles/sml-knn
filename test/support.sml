(* support.sml -- shared helpers for the sml-knn tests.

   Regression predictions are floating point, so comparisons go through an
   explicit epsilon (`approx`) rather than string or structural equality:
   `Real.toString` differs between MLton and Poly/ML, and predictions only match
   their closed-form expectations up to rounding. A loose `eps` (1e-9) pins the
   exact algebraic identities; `approxTol` takes a caller-supplied tolerance for
   the recovered-function tests. Classification labels are `string`s and compare
   exactly via the harness's `checkString`. *)

structure Support =
struct
  val eps = 1E~9

  fun approx (a, b) = Real.abs (a - b) <= eps

  (* approx with a caller-supplied tolerance. *)
  fun approxTol tol (a, b) = Real.abs (a - b) <= tol

  fun checkApprox name (expected, actual) =
    Harness.check name (approx (expected, actual))

  fun checkApproxTol tol name (expected, actual) =
    Harness.check name (approxTol tol (expected, actual))

  (* pin the exception itself, not just that something was raised *)
  fun checkEmpty name f =
    Harness.check name ((ignore (f ()); false) handle Knn.Empty => true | _ => false)
  fun checkInvalid name f =
    Harness.check name
      ((ignore (f ()); false) handle Knn.InvalidPoint _ => true | _ => false)
  fun checkDim name f =
    Harness.check name ((ignore (f ()); false) handle KdTree.Dim _ => true | _ => false)
end
