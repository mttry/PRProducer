# Data: CreativePR layout

**No dataset is released.** CreativePR is built from licensed template projects and stock
footage, and this repository ships only the code that constructs it: no cases, no media, no
annotations, no statistics files, no derived index. The pipeline expects your own material in
this layout (all roots configurable through `prp_config`):

```
$PRPRODUCER_CREATIVEPR_ROOT/<case_id>_training_dataset/
  pipeline/reverse/…            rendered reverse frames and per-step evidence
  source_correspondence.json    clip ↔ source media mapping
$PRPRODUCER_CREATIVEPR_SOURCE_ROOT/<case_id>/
  …/*.prproj                    the original project file(s)
$PRPRODUCER_CATALOG_DB          SQLite asset catalog (assets, assets_fts)
```

## Building cases from your own projects

```bash
# 1. Project → JSON (tracks, clips, keyframes, effect parameters)
python data_pipeline/prproj_reader/prproj_to_json.py --help

# 2. Reverse replay: JSON → ordered editing steps (what an editor did, step by step)
python data_pipeline/prproj_reader/json_to_tool_calls.py --help

# 3. Steps → atomic tool calls and forward training steps
python toolkit/atomic_tool_call_converter.py --help
python data_pipeline/prproj_reader/tool_calls_to_forward_training_steps.py --help

# 4. Export SFT rows (state, guidance, captions, target tool call)
python toolkit/export_ms_swift_qwen_omni_dataset.py --help
```

`prproj_reader` also contains the Mac-side helpers used to drive Premiere Pro through its UXP
plugin (open a project, render a preview, script an effect) — they require Premiere Pro and the
Adobe UXP Developer Tool and are not needed for dataset export.

## Licensing note

Case media is not redistributable. Building an equivalent dataset requires your own licensed
template projects and stock library; the converters are independent of the original sources.
