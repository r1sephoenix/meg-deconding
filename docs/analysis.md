# Analysis and interpretation

## Preceding context and phoneme responses

Both Qwen3 Base checkpoints score complete candidate word forms using up to 32 preceding words and an explicit end-of-word continuation probability. The pronunciation cohorts are identical for genuine and alternative phrases. An alternative comes from the same recording, at least 30 s away, in a different pause-defined segment with a disjoint input span. Matching accounts for pause status, pause length, and position within the segment.

The temporal response functions include acoustics, annotated phoneme features, lexical frequency, and probabilities from local sound sequences. The whole-word adjustment uses the surprise of the spoken word from the genuine text. Both fits share this control at word onset and at each selected phoneme. The comparison includes 1,896 phonemes in three primary test recordings and 3,510 phonemes across all four. Paired intervals resample 35 listeners and 30- or 60-s blocks within fixed recordings.

The contrast is positive for both checkpoints in each recording. The pooled 60-s intervals exclude zero. With 30-s blocks on the three primary recordings, the interval for 4B includes zero. This is a secondary analysis of four recordings, with alternative phrases introduced in the computation of the predictors.

## Modified multi-window retrieval

The decoder scores a fixed bank of excerpts from a held-out recording at annotated word onsets. It combines a contrastive MEG encoder with audio-to-MEG scores, regularised canonical correlation, and shared response estimates. The test banks contain 382, 313 and 467 candidate occurrences. The 3-s window starts 0.5 s before word onset. Longer spans add scores from neighbouring aligned windows. The displacement control keeps the central window and candidate bank fixed and replaces the surrounding MEG with mismatched times.

Word-form accuracy credits retrieval of the correct form. Exact-clip accuracy credits the exact occurrence. The 3-s comparison with the earlier ensemble uses the same bank and query occurrences.

## Held-out listeners

The portable encoder is fitted on 28 listeners and tested on seven other listeners on another recording. Calibration uses the first 60 s of a training recording for each new listener. Controls use MEG alone or calibration audio displaced in time. The reported 9-s results use the fixed test audio bank.

## Method references

- Brodbeck et al. (2022), parallel local and sentence context in speech perception. [eLife](https://doi.org/10.7554/eLife.72056)
- Heilbron et al. (2022), hierarchical phoneme prediction and contextual word probabilities. [PNAS](https://doi.org/10.1073/pnas.2201968119)
- Gwilliams et al. (2022), time course of phoneme encoding in natural speech. [Nature Communications](https://doi.org/10.1038/s41467-022-34326-1)
- Ovakimian et al. (2026), word offsets in encoding of continuous speech. [Brain Topography](https://doi.org/10.1007/s10548-026-01254-y)
- Défossez et al. (2023), contrastive retrieval from non-invasive brain recordings. [Nature Machine Intelligence](https://doi.org/10.1038/s42256-023-00714-5)
