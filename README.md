# PRProducer

Reference implementation of **PRProducer: Automated Video Creation with a Human-Like Creative Workflow**.

**Project page:** coming soon · **Paper (arXiv):** coming soon · **PREditor weights:** coming soon

Links will be added here when the project page, preprint, and model download are available.

PRProducer turns a short user instruction into an editable Adobe Premiere Pro project (`.prproj`)
by following the workflow of a professional editor: it collects and organises footage into a
nested sequence hierarchy, plans each step against the current composition, predicts the next
editing operation, and executes it on a real project state.

```
instruction ──► AssetCollector ──► EditPlanner ──► PREditor ──► ToolExecutor ──► .prproj + preview.mp4
                 (acquire,          (guidance +     (fine-tuned     (apply tool call,
                  caption,           step plan)      tool-call       re-render state)
                  organise)                         model)
```

| Component | Where | What it does |
|---|---|---|
| **AssetCollector** | [`asset_library/`](asset_library/) | Parses the instruction, searches a local asset catalog and stock APIs, generates missing visuals, captions media, and organises everything into a nested sequence hierarchy. |
| **EditPlanner** | [`asset_library/plan.py`](asset_library/plan.py), [`prproducer/creative_composite.py`](prproducer/creative_composite.py), [`prproducer/creative_two_stage.py`](prproducer/creative_two_stage.py) | Two-stage planning: per-sequence guidance plus a step-level edit plan over the sequence–track–clip hierarchy. |
| **PREditor** | [`prproducer/creative_resume_prediction.py`](prproducer/creative_resume_prediction.py), [`prproducer/qwen35_vllm_eval_client.py`](prproducer/qwen35_vllm_eval_client.py) | A fine-tuned Qwen3.5-9B that predicts the next tool call from the current state, media captions and guidance. |
| **ToolExecutor** | [`prproducer/creative_server_orchestrator.py`](prproducer/creative_server_orchestrator.py), [`toolkit/render_premiere_state_with_ffmpeg.py`](toolkit/render_premiere_state_with_ffmpeg.py) | Executes tool calls on the project state, validates the result, and renders the state with FFmpeg for observation. |

The dataset pipeline used to construct **CreativePR** lives in
[`data_pipeline/prproj_reader/`](data_pipeline/prproj_reader/):
it reads `.prproj` files, replays them backwards into per-step editing operations, and exports
SFT data for PREditor.

## Repository layout

```
prproducer/            runtime: orchestration, planning glue, editor client, tool execution
asset_library/         AssetCollector: retrieval, catalog, generation, matting, prompts
semantic_case_annotation/  media captioning used by the data pipeline
toolkit/               shared modules: tool-call codecs, geometry, renderer, prompt state
data_pipeline/         CreativePR construction (.prproj parsing, reverse replay, dataset export)
schemas/tool_schema_v3/  the 46-tool schema and system prompt used by PREditor
eval/                  evaluation protocols and scorers (creation + composition)
tests/                 unit tests
configs/               environment template
```

Module names in this repository are grouped by role; the paper's figure labels map onto them
one-to-one (see [`docs/architecture.md`](docs/architecture.md)).

## Quick start

```bash
python -m pip install -r requirements.txt
cp configs/env.example configs/env.local && $EDITOR configs/env.local   # paths, endpoints, keys
set -a && source configs/env.local && set +a

# 1. Asset catalog (needs your own licensed media library; see docs/data.md)
python asset_library/build_catalog_v2.py --help

# 2. Plan and prepare one case (AssetCollector + EditPlanner)
python -m prproducer.cli plan \
    --query "A 12-second wedding announcement with warm typography and soft transitions." \
    --case-id demo_01 --output-dir runs/demo_01 --width 1920 --height 1080 --fps 24

# 3. Serve the fine-tuned PREditor, then execute the plan (ToolExecutor)
bash scripts/serve_editor.sh /path/to/preeditor-checkpoint
python -m prproducer.cli render --plan runs/demo_01 --case-id demo_01 \
    --output-dir runs/demo_01/render --width 1920 --height 1080 --fps 24
```

`render` writes `run_manifest.json`, the per-step inputs/predictions/renders, and
`final_video` (an FFmpeg render of the final project state). Opening the state in Premiere Pro
requires the UXP helpers in `data_pipeline/prproj_reader/`.

Models are interchangeable: any OpenAI-compatible endpoint can serve the planning LLM
(`PRPRODUCER_LLM_BASE_URL`), the captioning VLM (`PRPRODUCER_CAPTION_BASE_URL`) and PREditor
(`PRPRODUCER_EDITOR_BASE_URL`). Setting `CREATIVE_EDITOR_MODEL` makes the orchestrator use an
API model instead of the local vLLM server — this is the "API editor" variant used in the
ablation.

## What is released

The release scope is **code and the PREditor model weights**, nothing else.
This repository contains the code; the separately hosted model download link is coming soon.

* **Included:** runtime, planning glue, tool schema, prompts, renderer, data-construction
  code, evaluation code, tests, and the fine-tuned PREditor checkpoint (hosted separately).
* **Not included:** the CreativePR dataset and any of its media, annotations, statistics or
  derived index files; the original template projects; stock footage; fonts; third-party
  rubric/protocol text.

The pipeline code expects your own licensed material: [`docs/data.md`](docs/data.md) describes
the directory layout and how to build cases from your own projects,
[`docs/training.md`](docs/training.md) lists the SFT configuration used for the paper.

## Evaluation

[`eval/creation/`](eval/creation/) contains the blind five-axis VLM scoring protocol for the
video-creation benchmark, and [`eval/composition/`](eval/composition/) the object-level
composition scorers (Timing, Layout, Effect, Relation) used for the CreativePR comparison and
ablation tables. Both directories document the exact prompts, schemas and aggregation.

## Tests

```bash
python -m pip install -r requirements.txt && python -m pytest -q tests
```

Tests that need Linux font paths, timecode-capable FFmpeg or the evaluation dataset are
skipped with a reason (`tests/environment_skips.txt`). The suite runs 463 tests on a clean
macOS environment; install `requirements-train.txt` for the training-stack tests.

## License and third-party assets

Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

No third-party source code is vendored. Every dependency is installed by the user through a
package manager or invoked as an external program; the complete inventory — component,
version, license, how it is pulled in, and known security issues — is in
[`docs/third-party-inventory.md`](docs/third-party-inventory.md)
(machine-readable copy: [`docs/third-party-inventory.csv`](docs/third-party-inventory.csv)).

Two items deserve attention when redistributing anything built on top of this repository:

* **FFmpeg** is invoked as a command-line tool, not linked. Distributing an FFmpeg binary
  built with GPL components (e.g. libx264) adds GPL-2.0 obligations.
* **Fonts** are not bundled: `scripts/fetch_fonts.py` downloads open-licence Google Fonts
  families (SIL OFL 1.1) and records the source URL and checksum, and the renderer falls back
  to system fonts otherwise.

Adobe Premiere Pro, Adobe Media Encoder and the Adobe UXP Developer Tool are trademarks of
Adobe Inc. This project generates project files and scripts them through Adobe's public APIs;
it does not redistribute Adobe software.

## Citation

```bibtex
@misc{prproducer2026,
  title     = {PRProducer: Automated Video Creation with a Human-Like Creative Workflow},
  year      = {2026}
}
```

Full citation details will be added when the preprint is available.
