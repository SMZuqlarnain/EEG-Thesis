# Paper decision

## Recommendation: (c) a different design

The current evidence does not support a strong standalone word-level retrieval claim: the tested neural models collapse to the training-frequency prior, C2/C3 do not show reliable word-related signal, C4 finds shared time-locked structure without convincing word-specific structure, and source alignment remains unverified. C3b and the corrected C5 permutation audit support a modest sentence-boundary effect, but that effect is not evidence of lexical decoding or verified word-level timing.

The next paper-ready design should begin with the source-file alignment pilot and then test a more controlled target, such as matched-frequency pairwise word discrimination, a coarse linguistic target, or decoding from the official word-level band features. If a later source rebuild verifies alignment and still yields a word-level null, that result could support a workshop negative-result paper. The present cache-only evidence is not sufficient for a thesis chapter as-is.

## Three main remaining threats to validity

1. **Unknown epoch provenance and label timing.** The cache lacks event times, physical window bounds, and the converter; no original MAT file was available for direct cross-match.
2. **Sentence-boundary confounding.** First/last-word detection can reflect sentence-onset or sentence-final structure, overlapping epochs, and position-related effects. It does not isolate word identity.
3. **Limited diagnostic scope.** The corrected permutation comparison used eight of 18 subjects to stay within the run-time limit; C2/C3b use simple hand-engineered features/models and do not establish absence of all within-subject EEG signal.
