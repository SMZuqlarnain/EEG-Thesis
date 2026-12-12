# Paper decision

## Recommendation: (c) a different design

The YAC pilot resolves the key ambiguity for one participant: all 3,269 cached rows match same-word source rawEEG at k=0, with 100% above-null match rate and mean best-segment correlation 1.0000 under the first-250-sample crop/end-zero-pad transform. This makes the word-key labels and the word-identity null credible for YAC. The current neural retrieval headline covers all 18 participants, however, while source conversion has been cross-checked for only YAC. The MAT file also lacks a sample rate and physical time units. Therefore the study-wide headline remains conditional on using the same conversion for the other participants.

Before making the negative result the main paper contribution, cross-match the other participant files and reconcile the 99 source sentence IDs missing from the cache plus five otherwise fixation-positive YAC keys. The official source also supports a stronger follow-up using author-provided word-level t1/t2/a1/a2/b1/b2/g1/g2 features or a matched-frequency pairwise/coarse-target design. Do not describe the 250 values as milliseconds or physiological bands until acquisition metadata is obtained.

## Three main remaining threats to validity

1. **Participant coverage:** only YAC has direct source confirmation; consistency of conversion for the remaining 17 participants is unverified.
2. **Physical timing and acquisition metadata:** the source lacks an explicit sample rate, units, filter history, channel labels/order, and event time origin, so the physical epoch window cannot be assigned.
3. **Diagnostic scope and cache omissions:** C2/C3 use simple models and targets; 99 sentence IDs and five eligible YAC word keys are absent from cached rows, and the sentence-boundary task does not isolate lexical decoding.
