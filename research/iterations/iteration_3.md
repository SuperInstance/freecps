# Iteration 3: target S1
*2026-12-26* — freecps workbench run

## 1. Executive Summary

Target: problem **S1**. Experiments run: k_sensor_budget, gap_table, boxplus_moments_mc. Claims settled: 0; demoted: 0.

## 2. Formal Setup

*One-variable free probability: cumulants, Phi* by Chebyshev-Gram-Schmidt; pairs by word-basis recursion.*

## 3. Main Results

### k_sensor_budget

```json
{
 "k": 2,
 "rows": [
  {
   "k": 2,
   "w": 0.25,
   "phi_star_X": 2.5639864868560576,
   "conjectured_phi_tuple": 18.56398648685606,
   "budget": 16.0,
   "candidate_floor": 4.0,
   "status": "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
  },
  {
   "k": 2,
   "w": 0.5,
   "phi_star_X": 2.5639864868560576,
   "conjectured_phi_tuple": 10.563986486856058,
   "budget": 8.0,
   "candidate_floor": 2.0,
   "status": "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
  },
  {
   "k": 2,
   "w": 1.0,
   "phi_star_X": 2.5639864868560576,
   "conjectured_phi_tuple": 6.563986486856058,
   "budget": 4.0,
   "candidate_floor": 1.0,
   "status": "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
  },
  {
   "k": 2,
   "w": 2.0,
   "phi_star_X": 2.5639864868560576,
   "conjectured_phi_tuple": 4.563986486856058,
   "budget": 2.0,
   "candidate_floor": 0.5,
   "status": "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
  },
  {
   "k": 2,
   "w": 4.0,
   "phi_star_X": 2.5639864868560576,
   "conjectured_phi_tuple": 3.5639864868560576,
   "budget": 1.0,
   "candidate_floor": 0.25,
   "status": "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
  }
 ],
 "statuses": {
  "tuple_formula": "conjectured (catalog S1)",
  "budget": "conjectured (follows from tuple formula)",
  "theorem_B_k1": "proved (Thm B, Iteration 2)"
 },
 "target": "S1",
 "note": "CONJECTURE explorer (catalog problem S1): the k-tuple formula Phi*(X; Y_1..Y_k) = Phi*(X
```

### gap_table

```json
[
 {
  "w": 0.2,
  "phi_flow": 2.5640967870893325,
  "delta": 7.4359032129106675,
  "floor": 5.0,
  "bound_ok": true,
  "w_delta": 1.4871806425821337
 },
 {
  "w": 0.5,
  "phi_flow": 1.0658858093921424,
  "delta": 2.9341141906078576,
  "floor": 2.0,
  "bound_ok": true,
  "w_delta": 1.4670570953039288
 },
 {
  "w": 1.0,
  "phi_flow": 0.5716419681442277,
  "delta": 1.4283580318557723,
  "floor": 1.0,
  "bound_ok": true,
  "w_delta": 1.4283580318557723
 },
 {
  "w": 2.0,
  "phi_flow": 0.339681092649707,
  "delta": 0.6603189073502931,
  "floor": 0.5,
  "bound_ok": true,
  "w_delta": 1.3206378147005862
 },
 {
  "w": 4.0,
  "phi_flow": 0.20038141978315768,
  "delta": 0.2996185802168423,
  "floor": 0.25,
  "bound_ok": true,
  "w_delta": 1.1984743208673692
 }
]
```

### boxplus_moments_mc

```json
{
 "law": "two_point_boxplus",
 "a": 1.0,
 "w": 0.2,
 "N": 512.0,
 "trials": 10.0,
 "kmax": 6.0,
 "theory": [
  0.0,
  1.2,
  0.0,
  1.88,
  0.0,
  3.4399999999999995
 ],
 "mc": [
  0.00018334314421596386,
  1.1994247716466035,
  0.00017837085282421672,
  1.8791391101819293,
  -0.00044768026967223484,
  3.439176114486736
 ],
 "rel_err": [
  0.00018334314421596386,
  0.00047935696116367205,
  0.00017837085282421672,
  0.0004579201159950227,
  0.00044768026967223484,
  0.00023950160269291354
 ],
 "max_rel_err": 0.00047935696116367205
}
```

## 4. Sanity Checks and Counterexample Search

Residuals and diagnostics are reported with each experiment above; degenerate-limit checks at the boundaries of all parameters.

## 5. Connections to Practice

*To be connected.*

## 6. Open Problem Catalog

*Not attached.*

## 7. Next Iteration Plan

*To be planned.*
