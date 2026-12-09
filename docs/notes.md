# Data, evaluation and speaker notes

## Which recordings went into each stage?

The only source was the instructor-supplied ESC-50 subset. Each of five animal folders has 40 clips. The 80 recordings in `others` supply ambient and non-target sounds. We used the seed to establish a reproducible baseline and simulated overlap by mixing clips. Forty recordings per animal limit the range of microphones, environments and vocalizations represented. A real farm recording remains an external test.

| Partition | ESC folds | Animal clips per species | Other clips | Use |
|---|---|---:|---:|---|
| Train | 1–3 | 24 | 53 | 3,600 randomized one-second windows |
| Validation | 4 | 8 | 14 | Eight synthetic minutes for post-processing selection |
| Test | 5 | 8 | 13 | Ten synthetic minutes for final evaluation |

Original filenames preserve the ESC fold, source ID, take and category. A source-ID scan found zero shared recording IDs between these partitions. Different synthetic minutes within a partition can reuse clips. The local dataset has no individual license manifest. Credit the [ESC-50 collection and its source records](https://github.com/karolpiczak/ESC-50) when reusing the audio. The project keeps the audio outside version control.

## From waveform to labels

Both detectors convert to mono at 22,050 Hz. Every 250 ms, a one-second window produces a 40-band log-mel image. Training selects windows with energy near their center and mixes zero, one or two animals with background at varying amplitudes. The active-window energy cutoff makes clip labels more local, but can include competing sounds and miss quiet calls.

The classical detector summarizes mel energy, variability, upper percentiles and cepstral changes. A regularized radial-basis kernel regressor predicts six independent scores from standardized features. The CNN learns three convolutional stages from the time-frequency image. It pools over time and trains six outputs with binary cross-entropy over 20 epochs. Both can assign two species to a window.

Each species has its own high and low thresholds. A strong frame confirms a candidate region, weaker neighboring frames extend it, and median smoothing and short-gap merging reduce fragmentation. A validation grid selected the settings by per-species event F1. The 250 ms hop gives four opportunities per second to place a boundary. The one-second acoustic context can still blur a short pause.

## What counted as a correct event?

One prediction and one reference must agree on species and fall within 0.5 seconds at **both** ends. Each reference is matched at most once. The ten test soundscapes contain 191 reference events. Labels come from non-silent spans of the inserted clips. Overlapping spans from one species form a single continuous reference event. Other species keep their own timelines.

| Species | Reference events | Classical event F1 | CNN event F1 |
|---|---:|---:|---:|
| Dog | 54 | .20 | .28 |
| Cat | 52 | .34 | .35 |
| Sheep | 21 | .04 | .09 |
| Cow | 41 | .25 | .21 |
| Rooster | 23 | .34 | .47 |
| **Micro overall** | **191** | **.25** | **.29** |

The classical detector matched 49 events, added 154 unmatched predictions and missed 142 references. Its precision was .24 and recall .26. The CNN matched 54, added 126 unmatched predictions and missed 137. Its precision was .30 and recall .28.

## Experiment: was the seed enough?

The brief calls the seed set "intentionally small" and asks whether it is enough. We tested this directly: same features, same models and the same training and tuning recipe, adding only extra audio. Everything was scored on the same 20 held-out minutes (fold 5, soundscape seeds 51 and 7), with event-merging settings re-tuned on the fold-4 validation recordings each time.

**Extra audio** (`scripts/fetch_extra.py`, not committed; `data/extra/manifest.csv` lists the source and license of each clip):

| Class | Extra clips | Source |
|---|---:|---|
| Dog | 881 | FSD50K `Dog` (422) + UrbanSound8K `dog_bark` (459) |
| Cat | 192 | FSD50K `Cat` + `Meow` |
| Rooster | 66 | FSD50K `Chicken_and_rooster` with a rooster keyword |
| Cow | 33 | FSD50K livestock clips with a cow keyword (no cow label exists) |
| Sheep | 21 | FSD50K livestock clips with a sheep keyword |
| Background | 1,586 | ESC-50 folds 1–3 other classes (hen, pig, crow…) + UrbanSound8K |

Any clip sharing a Freesound ID with a seed clip was dropped (about 10% of the FSD50K animal clips), so no test recording leaks into training. FSD50K was limited to 12 clips per uploader.

**Event F1 on the 20 held-out minutes:**

| Training data | Classical | CNN |
|---|---:|---:|
| Seed only, 3,600 windows (the first models) | .25 | .27 |
| Seed only, 8,000 windows, seed 42 / seed 7 | .25 / .24 | .28 / .25 |
| **Seed + extra, 8,000 windows, seed 42 / seed 7** | **.28 / .29** | **.33 / .30** |

The seed-only rows control for the larger number of training windows: without new audio, more windows don't help. The extra audio adds about +.04 (classical) and +.05 (CNN) on both random seeds, mostly by cutting false alarms (CNN: 274 → 185 unmatched predictions; precision .38).

**Per class (seed 42, seed only → seed + extra):**
- Dog false alarms halved (classical 115 → 59, CNN 76 → 33). Dog recall stays low: most short barks are still missed.
- Cat and rooster improve for both models.
- Sheep barely moves: only 2 extra minutes of sheep exist in FSD50K under our filters.
- Cow gets worse for the classical model (.40 → .30). Several FSD50K "cow" clips are bulls or chewing rather than mooing, because cow and sheep have no labels of their own and were picked by title keywords.

**Answer:** the seed was not enough. More varied audio helps exactly where we could find it (dog, cat, rooster) and not where we couldn't (sheep). Label quality matters as much as quantity (cow).

## Where the system fails

In the first test minute the CNN draws a cow event from 39.62 to 50.37 s. The references contain short breaks, including 40.97–41.27 s. One long prediction cannot match the separate calls at both ends. Temporal pooling and post-processing can bridge these gaps. This is a plausible explanation for the example, not a measured attribution to a single stage.

Sheep was the weakest class for both models. The CNN matched only 2 of 21 reference events. The sample is small and these source clips recur in different mixtures. Looking at recall beside the plot avoids treating a blank row as proof that no sheep called.

On a 250 ms grid, comparing the active species in the final timelines, micro F1 was .59 for classical and .68 for CNN. Of 257 frames containing multiple reference species, all active species were recovered in 77 and 81 frames respectively. On 1,367 background-only frames, the detectors reported at least one animal in 328 and 196 frames. Digital silence is covered separately by an automated test for both models.

## Local rehearsal

With the locked Python 3.12 environment installed, separate processes produced JSON and PNG for the second 60-second test recording in 6.41 seconds (classical) and 6.58 seconds (CNN), including startup. All 13 tests passed in this environment. Installation time is excluded.

## Ten-minute talk

| Time | Speaker | What to show |
|---|---|---|
| 0–2 min | Amjad | Input, output, ESC sources, splits and overlap training |
| 2–4 min | Amjad and Majd | Handcrafted features versus learned filters |
| 4–6 min | Rabeeh | Frame grid, thresholds, overlap and the 500 ms rule |
| 6–8 min | Majd | Side-by-side scores, sheep recall and cow boundary example |
| 8–10 min | Rabeeh | Open the JSON and the full timeline from the supplied recording |

If the live file contains a long quiet stretch, inspect the background lanes. For a missed call, distinguish a missing species label from a correct species whose boundaries fell outside the tolerance.
