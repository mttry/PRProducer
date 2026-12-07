<div align="center">
  <h2>PRProducer: Automated Video Creation with a Human-Like Creative Workflow</h2>
  <p>
    <a href="https://arxiv.org/abs/2612.05608"><img src="https://img.shields.io/badge/arXiv-2612.05608-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"/></a>
    <a href="https://mttry.github.io/PRProducer/"><img src="https://img.shields.io/badge/Project-Page-blue.svg?logo=googlechrome&logoColor=white" alt="Project"/></a>
    <a href="https://huggingface.co/multiitsuki/PREditor"><img src="https://img.shields.io/badge/PREditor-LoRA-yellow.svg?logo=huggingface&logoColor=white" alt="Model"/></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License"/></a>
  </p>
  <p>
    Tingshu Mou<sup>1,2,*</sup>, Jiayu Li<sup>1,*</sup>, Xincheng Shuai<sup>1</sup>, Wei Cheng<sup>2</sup>,
    Yixiao Fang<sup>2,&dagger;</sup>, Xianfang Zeng<sup>2</sup>,<br>
    Yuchen Zhang<sup>3</sup>, Yiying Yang<sup>1</sup>, Tiehua Zhang<sup>4</sup>,
    Gang Yu<sup>2,&Dagger;</sup>, Xingjun Ma<sup>1,&Dagger;</sup>
  </p>
  <p>
    <sup>1</sup>Fudan University &nbsp; <sup>2</sup>StepFun &nbsp;
    <sup>3</sup>Shanghai Jiao Tong University &nbsp; <sup>4</sup>Tongji University<br>
    <sub><sup>*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Project lead &nbsp; <sup>&Dagger;</sup>Corresponding authors</sub>
  </p>
</div>

<div align="center">
  <a href="./assets/teaser.jpg">
    <img src="./assets/teaser.jpg" alt="PRProducer teaser" width="800">
  </a>
</div>

**PRProducer** turns a short user instruction into an editable Adobe Premiere Pro project
(`.prproj`) by following the workflow of a professional editor. It consists of four components:

- **AssetCollector**: extracts visual concepts from the instruction, plans a nested sequence
  hierarchy, retrieves or generates the required assets, and captions them.
- **EditPlanner**: writes guidance for every asset in a sequence, covering its function, temporal
  placement, spatial layout, clip relations, and effect behavior.
- **PREditor**: a Qwen3.5-9B model fine-tuned on CreativePR that predicts the next tool call from
  the current asset, its guidance, the sequence metadata, and the rendered composition.
- **ToolExecutor**: executes the tool call on the project state, validates it, and re-renders the
  composition for the next step.

## News

- **2026-12**: The PREditor LoRA adapter is on
  [Hugging Face](https://huggingface.co/multiitsuki/PREditor). The paper is on
  [arXiv](https://arxiv.org/abs/2612.05608) and the
  [project page](https://mttry.github.io/PRProducer/) is live.
- **2026-11**: Code for inference, data construction, training, and evaluation is released.

## Method

<div align="center">
  <a href="./assets/method.jpg">
    <img src="./assets/method.jpg" alt="PRProducer pipeline" width="800">
  </a>
</div>

<p align="center"><em>Overview of PRProducer.</em></p>

PRProducer composes the project bottom-up along the sequence hierarchy. Before a sequence is
composed, EditPlanner produces guidance for all of its inputs. PREditor and ToolExecutor then
insert the inputs one by one; after each insertion the composition is re-rendered, so the next
prediction sees the actual result. A finished sequence becomes an input of its parent, and the
process repeats until the root sequence is complete.

## CreativePR

**CreativePR** contains 10,504 professional Premiere Pro projects. The 10,493 projects with
available metadata contain 653,489 sequences and 2,074,176 clip instances. Each project is
replayed backwards into an ordered trace of editing operations, which is converted into
step-level tool-call supervision for PREditor.

<div align="center">
  <a href="./assets/data_distribution.png">
    <img src="./assets/data_distribution.png" alt="CreativePR distribution" width="800">
  </a>
</div>

<p align="center"><em>Distribution of CreativePR.</em></p>

## Results

### Video Creation

VLM and human evaluation of video creation from 200 user instructions. All scores range from 1 to 9.

**VLM evaluation**

| Method | Timing ↑ | Layout ↑ | Visual Richness ↑ | Transition ↑ | Realism ↑ | Avg. ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours + DS Editor | 5.42 | 6.06 | 5.81 | 4.89 | 7.18 | 5.87 |
| Qwen-MM-Edit | 7.95 | 8.19 | 7.42 | 5.84 | 7.81 | 7.44 |
| MoneyPrinterTurbo | 3.44 | 6.13 | 4.48 | 4.70 | 6.82 | 5.11 |
| VideoAgent | 7.82 | 8.00 | 5.87 | 5.51 | 7.55 | 6.95 |
| Wan3.0 | 8.01 | 8.14 | 7.15 | 6.06 | 6.03 | 7.08 |
| MiniMax H3 | 7.59 | 7.47 | 6.66 | 6.07 | 6.85 | 6.93 |
| **PRProducer (Ours)** | **8.16** | **8.23** | **7.74** | **7.69** | **7.85** | **7.94** |

**Human evaluation**

| Method | Timing ↑ | Layout ↑ | Visual Richness ↑ | Transition ↑ | Realism ↑ | Avg. ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours + DS Editor | 6.07 | 4.14 | 4.69 | 2.98 | 7.29 | 5.03 |
| Qwen-MM-Edit | 7.24 | 6.42 | 6.25 | 5.78 | 7.41 | 6.62 |
| MoneyPrinterTurbo | 1.73 | 2.26 | 1.32 | 4.13 | 5.83 | 3.05 |
| VideoAgent | 6.83 | 5.91 | 5.48 | 5.48 | 7.30 | 6.20 |
| Wan3.0 | 7.26 | 6.59 | 7.03 | 5.95 | 5.77 | 6.52 |
| MiniMax H3 | 6.72 | 6.33 | 6.17 | 5.89 | 5.76 | 6.17 |
| **PRProducer (Ours)** | **7.42** | **7.14** | **7.42** | **7.78** | **7.65** | **7.48** |

*Ours + DS Editor* uses the same assets and guidance as PRProducer, with DeepSeek-V4.1-Flash in place of PREditor.

<div align="center">
  <a href="./assets/creation_showcase.jpg">
    <img src="./assets/creation_showcase.jpg" alt="Video creation showcase" width="800">
  </a>
</div>

### Video Composition on CreativePR

Composition with given assets and guidance, scored against the ground-truth project state.
All scores range from 0 to 1.

| Method | Timing ↑ | Layout ↑ | Effect ↑ | Relation ↑ | Avg. ↑ |
| --- | :---: | :---: | :---: | :---: | :---: |
| Ours + DS Editor | 0.7589 | 0.3718 | 0.1987 | 0.4410 | 0.4426 |
| Qwen-MM-Edit | 0.4081 | 0.4229 | 0.0997 | 0.2673 | 0.2995 |
| **PRProducer (Ours)** | **0.8507** | **0.7224** | **0.6135** | **0.8238** | **0.7526** |

<div align="center">
  <a href="./assets/composition_showcase.jpg">
    <img src="./assets/composition_showcase.jpg" alt="Video composition showcase" width="600">
  </a>
</div>

<p align="center"><em>From top to bottom: intro and logo reveal, lower third, title, transition, and slideshow.</em></p>

## Installation

```bash
git clone https://github.com/mttry/PRProducer.git
cd PRProducer
conda create -n prproducer python=3.10 -y
conda activate prproducer
pip install -r requirements.txt
```

FFmpeg must be available on `PATH`. Fonts are not bundled; download open-licence families with:

```bash
python scripts/fetch_fonts.py
```

Copy the environment template and fill in data paths, model endpoints, and API keys:

```bash
cp configs/env.example configs/env.local && $EDITOR configs/env.local
set -a && source configs/env.local && set +a
```

Any OpenAI-compatible endpoint can serve the planning LLM (`PRPRODUCER_LLM_BASE_URL`), the
captioning VLM (`PRPRODUCER_CAPTION_BASE_URL`), and PREditor (`PRPRODUCER_EDITOR_BASE_URL`).

## Quick Start

**1. Asset catalog.** AssetCollector searches a local catalog first and falls back to
Pexels / Pixabay (`PEXELS_API_KEY`, `PIXABAY_API_KEY`) and generation. Build a catalog from your
own licensed media library:

```bash
python asset_library/build_catalog_v2.py --help
```

**2. Plan and prepare one case** (AssetCollector + EditPlanner):

```bash
python -m prproducer.cli plan \
  --query 'Create a warm, refined coffee brand short for EMBER: first show a cafe interior with the title "Make time for a good cup"; then show pour-over coffee brewing with the title "Pour and steam"; finally present a flame logo and "EMBER COFFEE". The film is about 10 seconds long.' \
  --case-id comp_06 --output-dir runs/comp_06 --width 1920 --height 1080 --fps 24
```

`comp_06` is one of the 200 instructions in
[`eval/creation/queries.jsonl`](eval/creation/queries.jsonl); any of them can be passed here.

**3. Serve PREditor and compose the project** (PREditor + ToolExecutor):

```bash
bash scripts/serve_editor.sh /path/to/preditor-checkpoint
python -m prproducer.cli render --plan runs/comp_06 --case-id comp_06 \
  --output-dir runs/comp_06/render --width 1920 --height 1080 --fps 24
```

`render` writes `run_manifest.json`, the per-step inputs, predictions and renders, and
`final_video`, an FFmpeg render of the final project state. Every step is checkpointed, so an
interrupted run can be resumed with `--resume`. Setting `CREATIVE_EDITOR_MODEL` replaces PREditor
with an API model (the *Ours + DS Editor* setting above). Opening the result in Premiere Pro
requires the UXP helpers in [`data_pipeline/prproj_reader/`](data_pipeline/prproj_reader/).

### Reproducibility

The same instruction does not produce the same film twice: retrieval reads a live stock API and
the generative steps are sampled, so planning is not repeatable. A **run directory** is: its plan
and prepared assets are frozen and `render --resume` replays them exactly. See
[`docs/reproducibility.md`](docs/reproducibility.md).

## Training

PREditor is Qwen3.5-9B fine-tuned with LoRA (rank 8, alpha 32) using
[ms-swift](https://github.com/modelscope/ms-swift) for one epoch (6,830 steps, global batch 64).

Build the training data from your own Premiere Pro projects:

```bash
python data_pipeline/prproj_reader/prproj_to_json.py --help                      # .prproj -> JSON
python data_pipeline/prproj_reader/json_to_tool_calls.py --help                  # reverse replay
python data_pipeline/prproj_reader/tool_calls_to_forward_training_steps.py --help
python toolkit/export_ms_swift_qwen_omni_dataset.py --help                       # SFT rows
```

Then launch SFT:

```bash
pip install -r requirements-train.txt
swift sft \
  --model Qwen/Qwen3.5-9B --tuner_type lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 \
  --dataset /path/to/train.ms_swift.jsonl \
  --num_train_epochs 1 --per_device_train_batch_size 1 --learning_rate 1e-4 \
  --lr_scheduler_type cosine --max_length 11000 --bf16 true --gradient_checkpointing true \
  --attn_impl sdpa --deepspeed zero2.json --output_dir outputs/preditor-sft
```

See [`docs/data.md`](docs/data.md) and [`docs/training.md`](docs/training.md) for the data layout
and the full configuration.

## Evaluation

- [`eval/creation/`](eval/creation/): blind five-axis VLM scoring of finished videos
  (Timing, Layout, Visual Richness, Transition, Realism; 36 sampled frames per video).
- [`eval/composition/`](eval/composition/): state-level composition metrics on CreativePR
  (Timing, Layout, Effect, Relation), including the ablation runners.

See [`eval/README.md`](eval/README.md) for the protocols and aggregation.

## Tests

```bash
python -m pytest -q tests
```

Some tests need optional dependencies (`requirements-train.txt`), Linux font paths, a timecode-capable
FFmpeg, or the evaluation data; these are skipped or fail on a machine without them
(see `tests/environment_skips.txt`).

## Repository Structure

```text
PRProducer/
├── asset_library/             # AssetCollector: planning, retrieval, generation, matting
├── prproducer/                # EditPlanner, PREditor client, ToolExecutor, CLI
├── toolkit/                   # tool-call codecs, geometry, FFmpeg renderer, prompt state
├── semantic_case_annotation/  # media captioning
├── data_pipeline/             # CreativePR construction (.prproj parsing, reverse replay)
├── schemas/tool_schema_v3/    # 46-tool schema and PREditor system prompt
├── eval/                      # video creation and composition evaluation
├── configs/                   # environment template
├── scripts/                   # font download, PREditor serving
├── docs/                      # architecture, data, training, third-party inventory
├── tests/
└── assets/                    # README figures
```

The paper's components map onto these modules as described in
[`docs/architecture.md`](docs/architecture.md).

## Data and Checkpoints

| Resource | Status | Link |
| --- | --- | --- |
| Code | Released | this repository |
| PREditor LoRA adapter (SFT, checkpoint-6830) | Released | [multiitsuki/PREditor](https://huggingface.co/multiitsuki/PREditor) |
| CreativePR | Not released | built from licensed projects and media; see [`docs/data.md`](docs/data.md) |

The adapter is published on its own, to be applied to `Qwen/Qwen3.5-9B`. Load its
tokenizer rather than the base model's: training added 243 tokens that the base
tokenizer does not contain, and the model cannot read or emit a tool call without
them. The adapter repository documents the merge and the serving steps.

## Citation

```bibtex
@article{mou2026prproducer,
  title   = {PRProducer: Automated Video Creation with a Human-Like Creative Workflow},
  author  = {Mou, Tingshu and Li, Jiayu and Shuai, Xincheng and Cheng, Wei and Fang, Yixiao and
             Zeng, Xianfang and Zhang, Yuchen and Yang, Yiying and Zhang, Tiehua and Yu, Gang and
             Ma, Xingjun},
  journal = {arXiv preprint arXiv:2612.05608},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE). Third-party dependencies and
their licenses are listed in [`docs/third-party-inventory.md`](docs/third-party-inventory.md).
FFmpeg is invoked as an external program; distributing an FFmpeg build with GPL components adds
GPL obligations. Adobe Premiere Pro is a trademark of Adobe Inc.; this project does not
redistribute Adobe software.
