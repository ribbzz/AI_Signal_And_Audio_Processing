# Decisions and failure log

Write one line per decision or observed failure, as it happens. This file
becomes the "why we chose it" and "where it fails" parts of the presentation.

## Decisions

| Date | Who | Decision | Why / evidence |
| --- | --- | --- | --- |
| 2026-12-02 | Rabeeh | 1.0 s windows every 0.25 s, shared by both models | 0.25 s resolution is well inside the ±0.5 s tolerance; 1 s gives enough context for a bark or moo |
| 2026-12-02 | Rabeeh | Multi-label outputs (one sigmoid per class) | Animals overlap; one label per frame fails by design |
| 2026-12-02 | Rabeeh | Event merging: median smoothing, hysteresis, gap filling, minimum duration (per class, tuned on soundscapes) | Removes flicker and splits inside one vocalization |

## Failures observed

| Date | Who | Model | What failed | Likely cause |
| --- | --- | --- | --- | --- |

## Open questions

- **How granular are the teacher's events?** The soundscape ground truth splits a clip into separate events when its sounds are more than 0.3 s apart (each dog bark becomes its own event). If the teacher annotates "a dog barking for 4 s" as one event, our scores will look worse than they are. Decide together and keep `soundscapes.active_intervals(merge_gap_s=...)` consistent with the post-processing `min_gap_s`.
