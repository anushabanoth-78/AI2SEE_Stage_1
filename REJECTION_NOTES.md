# Stage 3: rejection notes

## Rule
NOT_FOUND if the best score is below a threshold, or if swapping a colour word
in the query improves the match by more than a margin.
Calibration chose threshold 0.0 (score cut-off unused) and margin 0.01.

## Calibration
Tuning: IDs with ID % 4 in (1, 2). Held out: the rest.
The original odd/even split was changed AFTER seeing the labels, because all
absent queries had even IDs.

## Labels
16 present, 4 absent (Q14, Q16, Q18, Q20). Labelled by hand, with AI help
reviewing the top-match frames.

## Results (baseline -> with rejection)
| Set | Absent rejected | Genuine lost |
|---|---|---|
| All 20 | 0/4 -> 2/4 | 0/16 -> 3/16 |
| Tuning | 0/2 -> 1/2 | 0/8 -> 1/8 |
| Held out | 0/2 -> 1/2 | 0/8 -> 2/8 |

## Failures and limits
- Still accepted: Q14 (no colour word, so the rule cannot act) and Q20.
- Wrongly rejected: Q04, Q08, Q10. The colour-swap check is likely too crude.
- Q15 is present, but the top result shows the wrong scene.
- "Genuine kept" does not mean the returned timestamp is correct.
- Very small evaluation set, so these rates are unreliable.
