# Reproducibility

The same instruction does not produce the same film twice, and will not reproduce the films shown
in the paper. Retrieval queries a live stock API whose results change over time, image and video
generation is sampled without a fixed seed, and the planning endpoints are not bit-reproducible
even at temperature 0. Any of these alone is enough to change which assets are chosen and where
the model puts them.

What *is* reproducible is a run directory. `creative_plan.json` and `prepared_assets.json` freeze
the assets and the plan, each step's prediction is checkpointed, and `render --resume` replays
them. Two runs of the same directory therefore produce the same film, and a run directory is the
right unit to archive, share or cite.

```bash
python -m prproducer.cli render --plan runs/demo_01 --case-id demo_01 \
  --output-dir runs/demo_01/render --width 1920 --height 1080 --fps 24 --resume
```

Everything after planning is a deterministic function of the run directory and the editor
checkpoint: the same state, the same predicted tool calls, the same FFmpeg render. Planning is not,
because it reads the world — the stock catalog and the generative models — which moves.
