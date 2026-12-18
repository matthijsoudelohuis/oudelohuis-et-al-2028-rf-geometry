# RF v2 vs v1: quality metric and threshold (02f/02g, December 2026)

GR deconv, 12 sessions. Per session, then mean ± SEM / t across sessions; paired test against BASE = v1 r2 > 0.1
(the old default). Full tables: `summary_rf_v2_quality.csv`.

Measures:
- **Local jitter:** median |RF − median RF of selected neighbours within 50 µm (xy, same area)|, in degrees. Lower is better.
- **Near − far:** noise correlation at |ΔRF| 0–15° minus 30–50°, for V1-V1, PM-PM and V1-PM.
- **Co-tuned CSI:** surround collinear − perpendicular, Δori ≤ 22.5°, within area (more negative = stronger).

## Neurons per session

| selection | V1 | PM |
|---|---|---|
| v1 r2>0.1 | 859 | 396 |
| v2 r2>0.1 | 877 | 454 |
| v2 r2>0.2 | 721 | 157 |
| v2 sig (r2 > shuffle threshold) | 638 | 95 |
| v2 sig & split<10 | 468 | 31 |

## Local jitter (deg)

| selection | V1 | PM |
|---|---|---|
| v1 r2>0.1 | 5.52 | 46.6 |
| v2 r2>0.1 | 5.66 | 44.9 |
| v2 sig | 4.41 | 11.4 (10 sessions) |
| v2 sig & split<10 | 4.07 | 9.4 (7 sessions) |
| top 20 % by r2_v1 | 3.83 | 39.7 |
| top 20 % by r2_v2 | 3.82 | 23.3 |
| top 40 % by r2_v1 | 4.25 | 40.1 |
| top 40 % by r2_v2 | 4.21 | 35.8 |

## Near − far (t across sessions)

| selection | V1-V1 | PM-PM | V1-PM |
|---|---|---|---|
| v1 r2>0.1 | 7.89 | 4.55 | 2.56 |
| v2 r2>0.1 | 7.57 | 4.87 | 3.21 |
| top 60 % by r2_v2 | 7.82 | 5.07 | 3.87 |
| v2 r2>0.2 | 7.55 | 2.87 (11) | 1.36 |
| v2 sig | 6.01 | 3.02 (10) | 1.55 |

## Co-tuned CSI (t across sessions)

| selection | V1-V1 | PM-PM |
|---|---|---|
| v1 r2>0.1 | −4.11 | +0.40 |
| v2 r2>0.1 | −3.97 | −0.87 |
| v2 r2>0.2 | −4.15 | +0.63 (9) |
| v2 sig | −2.64 | +1.03 (7) |

## Conclusions

1. **v2 is as good as or better than v1, never clearly worse.** In V1 the two versions are equivalent at matched N
   (jitter 3.82 vs 3.83° in the top 20 %). In PM, v2's r² ranks RFs much better: the top 20 % by r²_v2 has jitter
   23° vs 40° for v1. v2 r2>0.1 also keeps 15 % more PM neurons than v1 r2>0.1, at the same jitter.
2. **The correlation measures barely depend on the version.** V1-PM near − far improves from t 2.6 to 3.2 (v2 r2>0.1)
   and to 3.9 (top 60 % by r²_v2). PM-PM improves slightly. None of the differences from BASE is significant
   (paired p > 0.1).
3. **Strict thresholds hurt the correlation measures.** Significance, split-half and r² > 0.2 filters give the
   lowest jitter. They also leave too few PM neurons (95, 31 and 157 per session) and drop sessions. V1-PM decay
   falls to t ≈ 1.5, and the V1 co-tuned CSI weakens (t −4.1 → −2.6). Pair count matters more than RF precision
   for these pooled measures.
4. **Normalizing r² by the shuffle threshold (r2z) does nothing to the ranking within a session**, because the threshold
   is constant per session. It is useful only as an absolute cut across sessions (= `rf_sig`).
5. **PM RFs remain noisy even with v2.** Median local jitter is ~45° at r² > 0.1, so a large share of PM "RFs" are
   unreliable. The ΔRF effects survive this because the noise is unbiased. Analyses that need precise single-neuron
   PM RF positions should use `rf_sig_F` (or r² > 0.2).

**Recommendation:** use v2 (already the standard names in the datasets) and keep `params['r2_thr'] = 0.1` for pairwise
ΔRF analyses. Use `rf_sig_F` (optionally with `rf_split_F` < 10°) only where single-neuron RF precision matters
(RF maps, magnification, RF size, labeled-cell RF positions).
