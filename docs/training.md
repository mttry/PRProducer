# Training PREditor

PREditor is Qwen3.5-9B fine-tuned with LoRA on the clip-track-v2 export
(437,169 rows covering 4,817 cases). The paper reports SFT only; the GRPO stage that appears in
early drafts is disabled and is not required to reproduce the reported results.

## Exact configuration

| item | value |
|---|---|
| base model | Qwen3.5-9B |
| tuner | LoRA, `all-linear`, rank 8, alpha 32, dropout 0.05 |
| epochs | 1 (6,830 steps at global batch 64) |
| batch | 1 per device × grad-accum 1 × 64 NPU, global 64 |
| optimizer | lr 1e-4, cosine, warmup 0, weight decay 0.1 |
| precision | bf16, DeepSpeed ZeRO-2 |
| max length | 11,000 tokens, `group_by_length`, lazy tokenize |
| attention | `sdpa` |
| video input | caption-saliency sampling, fps 2, 1–16 frames, pixels 37632–99568 |
| audio | audio *tool-call targets* kept, audio *inputs* disabled |
| checkpoints | every 500 steps |

The paper's results use `checkpoint-6830`, served with vLLM (data parallel 8, tensor parallel 1,
`max-model-len` 15104).

## Data preparation

1. Export per-step rows from CreativePR (see [`docs/data.md`](docs/data.md)).
2. Convert to clip-track-v2: one clip per video/audio track, Track Matte / Set Matte references
   remapped, native transitions dropped, explicit audio steps kept
   (`toolkit/clip_track_state.py`).
3. Validate the export: replay each row, re-score the resulting state against the target, and
   drop any sequence whose replay does not reproduce it.

## Launching

Training uses ms-swift. Any launcher that honours the table above works; on your own hardware:

```bash
swift sft \
  --model Qwen/Qwen3.5-9B --tuner_type lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 \
  --dataset /data/prproducer/clip_track_v2/train.ms_swift.jsonl \
  --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0 \
  --max_length 11000 --bf16 true --gradient_checkpointing true \
  --attn_impl sdpa --deepspeed zero2.json --output_dir outputs/preeditor-sft
```

Serving: `scripts/serve_editor.sh outputs/preeditor-sft/checkpoint-6830` after merging the
adapter, or point vLLM at the LoRA adapter directly.

## Checkpoint provenance (important)

The video-creation table was produced by **SFT checkpoint-6830** for all 200 reported cases;
the later RL-4000 checkpoint belongs to the layout/guidance experiments that are *not* in the
paper. Use the SFT checkpoint to reproduce the reported numbers.
