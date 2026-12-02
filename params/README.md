Post-processing settings per model, read by run.py as params/<model>.json.

```json
{
  "default": {"on": 0.5, "off": 0.35, "median_frames": 3, "min_gap_s": 0.5, "min_dur_s": 0.3},
  "rooster": {"min_dur_s": 0.6}
}
```

Classes not listed use "default"; any field not given uses the built-in default.
