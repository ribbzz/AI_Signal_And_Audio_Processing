# Data, evaluation and speaker notes

## Which recordings went into each stage?

The first models used only the instructor-supplied ESC-50 subset. The final models add extra audio from FSD50K, UrbanSound8K and the rest of ESC-50 (see *Experiment: was the seed enough?*). Each of five animal folders has 40 clips. The 80 recordings in `others` supply ambient and non-target sounds. We used the seed to establish a reproducible baseline and simulated overlap by mixing clips. Forty recordings per animal limit the range of microphones, environments and vocalizations represented. A real farm recording remains an external test.

| Partition | ESC folds | Animal clips per species | Other clips | Use |
|---|---|---:|---:|---|
| Train | 1–3 | 24 | 53 | Randomized one-second windows (3,600 for the first models; 8,000 plus extra audio for the final models) |
| Validation | 4 | 8 | 14 | Eight synthetic minutes for post-processing selection |
| Test | 5 | 8 | 13 | Ten synthetic minutes for final evaluation |

Original filenames preserve the ESC fold, source ID, take and category. A source-ID scan found zero shared recording IDs between these partitions. Different synthetic minutes within a partition can reuse clips. The local dataset has no individual license manifest. Credit the [ESC-50 collection and its source records](https://github.com/karolpiczak/ESC-50) when reusing the audio. The project keeps the audio outside version control.

## From waveform to labels

Both detectors convert to mono at 22,050 Hz. Every 250 ms, a one-second window produces a 40-band log-mel image. Training selects windows with energy near their center and mixes zero, one or two animals with background at varying amplitudes. The active-window energy cutoff makes clip labels more local, but can include competing sounds and miss quiet calls.

The classical detector summarizes mel energy, variability, upper percentiles and cepstral changes. A regularized radial-basis kernel regressor predicts six independent scores from standardized features. The CNN learns three convolutional stages from the time-frequency image. It pools over time and trains six outputs with binary cross-entropy over 20 epochs. Both can assign two species to a window.

Each species has its own high and low thresholds. A strong frame confirms a candidate region, weaker neighboring frames extend it, and median smoothing and short-gap merging reduce fragmentation. A validation grid selected the settings by per-species event F1. The 250 ms hop gives four opportunities per second to place a boundary. The one-second acoustic context can still blur a short pause.

## What counted as a correct event?

One prediction and one reference must agree on species and fall within 0.5 seconds at **both** ends. Each reference is matched at most once. The table below is for the **first, seed-only models** on the ten test soundscapes (191 reference events); results for the final models are in the experiment section. Labels come from non-silent spans of the inserted clips. Overlapping spans from one species form a single continuous reference event. Other species keep their own timelines.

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

## How strict is our scoring?

Our scorer requires **both** the start and the end to be within 0.5 s. The brief only says "a +/- 500 ms margin for your event detections", so we also scored the same predictions (20 held-out minutes) with looser rules:

![Event F1 by matching rule](scoring-rules.png)

| Matching rule | Classical (first → final) | CNN (first → final) |
|---|---:|---:|
| Both ends within 0.5 s (ours) | .25 → .28 | .27 → .33 |
| Start within 0.5 s only | .41 → .44 | .46 → .53 |
| Any overlap in time | .51 → .54 | .59 → .64 |

The same detections roughly double in F1 between the strictest and the loosest rule, so **most errors are about exact boundaries, not about the wrong animal**. If calls of one animal less than 1 s apart count as one event (e.g. a barking spell), the final CNN reaches .76 with "any overlap". We report the strict number as our main result.

![Reference vs first and final CNN on one held-out minute](extra-data-example.png)

On this typical held-out minute (strict F1 .37 → .44), the extra audio removes the rooster false alarms between 37 and 46 s, while sheep and cow are found in the right places with boundaries about a second off. Both CNNs merge the quick meows at 41–46 s and miss the early dog barks. The final CNN adds a false cow on top of a sheep call (cow/sheep confusion).

## Two attempts to sharpen boundaries (both failed)

Because boundaries looked like the main error, we tried to fix them in post-processing. Settings were tuned on the fold-4 validation minutes and checked on the 20 test minutes.

1. **Snap boundaries to the audio (energy envelope + spectral-flux onsets).** Trim each event to where the mix is loud, split it at quiet gaps, snap starts to onsets. No setting beat "off" on validation (CNN F1 .346 off vs .22–.26 on). Reason: in a mix, the animal is only about 3 dB louder than the background and the other animals (median −28 dB inside true events vs −31 dB for the loudest 10% outside), so loudness cannot tell where *this* animal starts.
2. **Decide every 0.1 s instead of every 0.25 s.** No gain (classical .25, CNN .26). Each decision still looks at a 1 s window, so the model's timing stays blurred by about ±0.5 s.

A closer look also corrected our diagnosis: boundaries are not biased on average (median start error −0.12 s, 77% of starts within 0.5 s); the strict rule mostly fails on **ends** (about 40% more than 0.5 s off) and on merged or split calls. Fixing that needs a model that decides per short frame; we tried exactly that next (see the CRNN experiment below).

## Experiment: a CRNN that labels every 23 ms

Because timing looked like the main error, we tried the course's sequence models: a **CRNN** (`src/farmsed/crnn/`). Three convolution blocks pool only along frequency, so every 23 ms frame keeps its own feature vector; a two-layer bidirectional GRU reads the frames in order and outputs five animal scores per frame. It trains on 12,000 ten-second mixtures from folds 1–3 plus the extra audio, labelled frame by frame from the exact call times (`scripts/train_crnn.py`, about 5 minutes on an RTX 2070); fold 4 picks the epoch and tunes the event settings; fold 5 is untouched.

**Same 20 held-out minutes, strict event F1:**

| Model | Seed 42 | Seed 7 | Precision (seed 42) | Recall (seed 42) |
|---|---:|---:|---:|---:|
| CNN (final) | .33 | .30 | .38 | .29 |
| CRNN | .34 | .33 | .46 | .27 |

Per class (seed 42) the CRNN is best on sheep (.28 vs .11), cat (.39 vs .34) and rooster (.56 vs .54), and worst on dog (.15 vs .24).

**Did the timing get sharper?** Partly. Among calls each model finds at all:

| | CNN | CRNN (seed 42 / 7) |
|---|---:|---:|
| Calls found (any overlap) | 68% | 65% / 67% |
| Median start error | 0.33 s | 0.16 s / 0.15 s |
| Median end error | 0.39 s | 0.29 s / 0.35 s |
| Found calls with both ends within 0.5 s | 43% | 42% / 38% |

Frame-level labels **halve the start error**, but ends and merged or split calls stay hard, and about a third of the calls are never detected by any model. So the strict score is now limited less by the decision rate and more by recognising unseen animals in a mixture (detection) and by where a call *ends* when background is as loud as the animal.

**Decision:** the CRNN is about as good as the CNN overall (slightly better on both seeds, much more precise, but not a clear win), so the CNN stays our deep learning model for the demo. The CRNN is available as `run.py --model crnn`.

## Hybrid: averaging all three models

The models make different mistakes (the CNN is better on dogs, the CRNN on sheep and far more precise), so we averaged them. `src/farmsed/hybrid/` puts the classical and CNN scores on the CRNN's 23 ms grid (linear interpolation) and takes a weighted average per animal. `scripts/tune_hybrid.py` tries every weight combination in steps of 0.25 and re-tunes the event settings for each, on the fold-4 validation minutes only. Best: **50% classical, 25% CNN, 25% CRNN** (validation F1 .43; every mix beat the CRNN alone, .37, and several were within .02, so the exact weights matter little).

**Strict event F1 on held-out fold-5 minutes:**

| Model | Test set 1 (20 min) | Test set 2 (20 fresh min) | Average |
|---|---:|---:|---:|
| Classical | .28 | .33 | .31 |
| CNN | .33 | .37 | .35 |
| CRNN | .34 | .43 | .39 |
| **Hybrid** | **.40** | **.44** | **.42** |

On test set 1 the hybrid matches 136 calls (CNN 114) at precision .49; per animal it is best on sheep (.42), cow (.47) and rooster (.64), but dogs stay weak (.18). Looser rules: .56 (start only) and .64 (any overlap). It runs in about 4 s per minute (`run.py --model hybrid`).

**How sensitive is it to the weights?** We also tried 40/30/30 and equal weights, each with its own event settings tuned on fold 4. All three tie on validation (.432–.433), but on the two test sets they average .42 (50/25/25), .42 (equal) and .37 (40/30/30). The weights themselves barely matter: the drop comes from the per-animal settings, which flip when tuned on only 8 validation minutes (rooster: start threshold .25 instead of .40 and gap merging .55 s instead of .10 s, test F1 .38 instead of .62). We keep 50/25/25 because it was chosen before looking at test scores; picking by test score would be tuning on the test set. The hybrid's gain over the CNN is real on both test sets, but its exact size is uncertain; tuning on more validation minutes is the fix.

## Experiment: a learned head on top of the hybrid (stacking)

Instead of one fixed 50/25/25 mix, a small trained head could decide per animal whom to trust ("for dog, listen to the CNN"). `src/farmsed/stacked/` fits one logistic regression per animal on the three models' score logits (on the CRNN's 23 ms grid), frame by frame. It is trained on 40 new fold-4 minutes, which the base models never trained on (`scripts/train_stacked.py`), event settings are tuned on the fold-4 validation minutes, and fold 5 is the test.

Learned weights, variant "own" (each animal sees only its three scores; larger = more trust):

| Animal | Classical | CNN | CRNN |
|---|---:|---:|---:|
| dog | −0.05 | 0.43 | 0.83 |
| cat | 0.39 | 0.20 | 0.91 |
| sheep | 0.02 | 0.00 | 1.04 |
| cow | 0.12 | 0.19 | 0.72 |
| rooster | 0.51 | 0.49 | 0.66 |

| Combiner | Parameters per animal | Validation | Test 1 | Test 2 |
|---|---:|---:|---:|---:|
| Fixed hybrid 50/25/25 | shared mix | .43 | **.40** | **.44** |
| Learned head, own scores | 4 | .43 | .37 | .42 |
| Learned head, all 15 scores | 16 | **.47** | .31 | .33 |

Validation picked the 15-score head, and it was the worst on test: it **overfits**. Fold 4 has only 8 clips per animal, reused across all 40 training minutes and the validation minutes, so the head learns those clips and validation cannot see it. The fewer parameters, the better it generalises; the fixed hybrid (no per-animal parameters) is still the best. The head did learn the intended idea (the CNN matters for dogs, the classical model barely for dogs and sheep), but it would need much more independent audio. `run.py --model stacked` runs the per-animal variant.

## Where the system fails

In the first test minute the first (seed-only) CNN draws a cow event from 39.62 to 50.37 s. The references contain short breaks, including 40.97–41.27 s. One long prediction cannot match the separate calls at both ends. Temporal pooling and post-processing can bridge these gaps. This is a plausible explanation for the example, not a measured attribution to a single stage.

Sheep was the weakest class for both models. The CNN matched only 2 of 21 reference events. The sample is small and these source clips recur in different mixtures. Looking at recall beside the plot avoids treating a blank row as proof that no sheep called.

On a 250 ms grid, comparing the active species in the final timelines, micro F1 was .59 for classical and .68 for CNN. Of 257 frames containing multiple reference species, all active species were recovered in 77 and 81 frames respectively. On 1,367 background-only frames, the detectors reported at least one animal in 328 and 196 frames. Digital silence is covered separately by an automated test for both models.

## Local rehearsal

Final models, 9 December, fresh clone of the branch: `uv sync --locked --extra dl` plus the 13 tests took 18 s. On a new held-out minute delivered as a 44.1 kHz stereo file (the format we might receive), both models produced their JSON and plot in 7.3 s together (classical 1.2 s, CNN 2.2 s plus startup); strict event F1 on that minute was .28 (classical) and .31 (CNN). Earlier rehearsals also covered a 48 kHz 24-bit file with spaces in its name, a 75 s recording, and the Colab backup notebook's code (run locally; the Colab runtime itself is untested).

## Talk plan (docs/presentation.pdf)

| Slides | Speaker | Content | Time |
|---|---|---|---|
| 1–4 | Amjad | Title, task, data splits, was the seed enough? | about 3.5 min |
| 5 | Amjad + Majd | The classical model and the CNN | about 1.5 min |
| 6 | Rabeeh | From scores to events | about 1 min |
| 7–9 | Majd | Classical vs CNN, timing vs wrong animal, one minute up close | about 3 min |
| 10–13 | Rabeeh | Three timing fixes, the CRNN, the hybrid, the brief point by point | about 3.5 min |
| 14 | Rabeeh | Live: the teacher's recording (result evaluation) | 10 min slot |
| 15 | All | Questions, with backup slides A–E | 10 min slot |

Full wording per slide: docs/speaker-script.pdf. The talk runs a bit over 10 minutes; say slides 9–13 faster if needed. In the result evaluation, for each miss say whether it is a wrong animal or a correct animal with boundaries outside 0.5 s, and compare the three outputs (classical, CNN, hybrid).
