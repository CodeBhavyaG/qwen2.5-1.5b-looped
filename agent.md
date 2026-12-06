# Loop Transformer Training Plan for T4 GPU (Revised v3)

## 0. What this plan is

**v1 — Fix the 1.5B loop baseline first.** ChatML data, fixed 3-loop layout, all 28 base layers, canonical adapter export, merge parity. No teacher, no folding.

**v2 — Add 7B distillation.** Top-k teacher logits on 5–10K samples into the fixed loop. No folding.

**v3 — Concertina fold + full core fine-tune + input injection + variable loops.** Research phase, only after v1/v2 are stable.

**Targets**

| Stage | 5 prompts | HumanEval | MBPP 3-shot | Time |
|---|---:|---:|---:|---:|
| v1 | ≥4/5 | 65–72% | 45–52% | 1–2 h |
| v2 | 5/5 | 68–74% | 48–55% | 6–8 h |
| v3 | 5/5 | 70–75% | 50–57% | 15–20 h |

The 7B teacher is a **logit teacher**, not a weight initializer. A 7B model cannot initialize a 1.5B student: hidden sizes and layer counts differ.

---

## 1. Evidence from the last run

| Run | 5-prompt | HumanEval | MBPP 3-shot |
|---|---:|---:|---:|
| Base Qwen2.5-Coder-1.5B | 5/5 | 0.74 | 0.54 |
| Looped untrained | 0/5 | — | — |
| Phase 1, 500 steps | 3/5 | — | — |
| Phase 2, 1000 steps | 3/5 | — | — |
| Merged 48-layer model | — | 0.42 | 0.06 |

Failures were surface-level, not reasoning:

- `reverse`: missing one closing `)`.
- `evens`: generated `def evvens(...)`.
- `factorial`, `palindrome`, `fib`: correct.

Training loss fell in Phase 2 but the 5-prompt score did not move. More steps were not the bottleneck.

Merge log:

```text
Found missing adapter keys ... layers.18 ... layers.41
336 missing keys
```

Those are duplicate shared-core copies. The merge/export path was not a clean round trip.

---

## 2. Non-negotiable fixes

1. **ChatML everywhere.** Training, 5-prompt eval, and lm-eval must use the same chat template. No `### Instruction` training while evaluating ChatML.
2. **Fixed graph.** Build the looped layer list once. Never rebuild `model.layers` during training.
3. **Canonical adapter keys.** Export only prelude + first core copy + coda. Drop duplicate core keys.
4. **Merge parity gate.** Merged model must match the in-memory model within one prompt on the 5-prompt set before any benchmark is trusted.
5. **Full fine-tune saves full weights.** `PeftModel.save_pretrained` saves only adapters. Full core updates need a full model checkpoint.
6. **No 4-bit full fine-tune.** Load the trainable core in fp16; frozen parts may stay 4-bit.
7. **Top-k teacher logits.** Full-vocab logits for 40K samples is ~12 TB.
8. **Input injection needs a custom forward.** A repeated `ModuleList` cannot implement `Y_{t+1} = core(Y_t + P)`.

---

## 3. Compute reality on the observed T4

Observed: **500 LoRA steps = 52:40**, about **6.3 s/step**.

| Work | Steps / samples | Realistic time |
|---|---:|---:|
| v1 LoRA | 500 | ~1 h |
| v1 eval | 5 prompts + limit 50 | ~0.5 h |
| v2 teacher top-k | 10K × 1024 | 2–4 h |
| v2 student distill | 1500 | ~2.5 h |
| v2 eval | limit 50 | ~1 h |
| v3 full core | 3000 | 10–15 h |
| v3 eval/export | — | ~2 h |
| **v1+v2** | — | **~7–9 h** |
| **v3 adds** | — | **~15 h** |

6000 steps at LoRA speed is already ~10.5 h. Full core fine-tune is slower. Plan for **20–25 h total**, split across Colab sessions with checkpoint/resume. Do not trust a 9–12 h estimate.

Checkpoint every 100 steps to Google Drive; support `resume_from_checkpoint`.

---

## 4. v1 — Fixed 1.5B loop baseline

### 4.1 Architecture

Use all 28 base layers. Drop nothing.

```text
Prelude (unlooped):  layers 0–5    (6 layers)
Core (looped 3×):    layers 6–17   (12 layers × 3 = 36 layers)
Coda (unlooped):     layers 18–27  (10 layers)
──────────────────────────────────────────────────────────
Stored unique:       28 layers
ModuleList entries:  6 + 36 + 10 = 52
Effective depth:     52 layers
```

Build once, before LoRA:

```python
import torch.nn as nn

layers = model.model.layers
prelude = [layers[i] for i in range(0, 6)]
core    = [layers[i] for i in range(6, 18)]
coda    = [layers[i] for i in range(18, 28)]

model.model.layers = nn.ModuleList(prelude + core * 3 + coda)
model.config.num_hidden_layers = 52
if hasattr(model.config, "layer_types"):
    model.config.layer_types = ["full_attention"] * 52
```

No `LoopScheduleCallback`. No step-100/300 rebuild.

### 4.2 Data format

Load the tokenizer before building the dataset. Format every sample through the chat template:

```python
msgs = [
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": output},
]
text = tok.apply_chat_template(msgs, tokenize=False)
```

Use CodeAlpaca-20k filtered to Python-like outputs (`def ` or `class `), up to 3000 samples. Split 95/5 train/val.

If the installed TRL supports `assistant_only_loss=True`, use it to avoid training on user tokens. Otherwise train on the full conversation.

### 4.3 Training

```python
SFTConfig(
    dataset_text_field="text",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    max_steps=500,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=5,
    optim="paged_adamw_8bit",
    fp16=True,
    gradient_checkpointing=True,
    max_length=1024,
    packing=False,
    report_to="none",
    output_dir="./loopcoder-v1-out",
    seed=3407,
)
```

LoRA: `r=16`, `lora_alpha=16`, dropout 0, target `q/k/v/o/gate/up/down`, Unsloth gradient checkpointing.

Evaluate checkpoints 100/200/300/400/500 on the 5 prompts. Keep the best adapter, not the last.

If the model forgets too much, restrict LoRA to core layers only. Do not add more steps until checkpoints are compared.

### 4.4 Canonical adapter export

The 52-entry ModuleList contains duplicate core references at `6–17`, `18–29`, `30–41`. `state_dict()` emits duplicate keys. Keep only:

```text
layers.0–17     prelude + first core copy
layers.42–51    coda
```

```python
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
import re, shutil, os

sd = get_peft_model_state_dict(model)
keep = lambda k: re.search(r"layers\.(?:[0-9]|1[0-7]|4[2-9]|5[01])\.", k)
sd = {k: v.contiguous() for k, v in sd.items() if keep(k)}

os.makedirs("./loopcoder-v1-lora-canonical", exist_ok=True)
save_file(sd, "./loopcoder-v1-lora-canonical/adapter_model.safetensors")
shutil.copy("./loopcoder-v1-lora/adapter_config.json",
            "./loopcoder-v1-lora-canonical/adapter_config.json")
```

The canonical adapter must load with **no missing-key warnings** into the same 52-entry layout.

### 4.5 Merge and parity

Load the base in fp16, not 4-bit:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import copy, torch.nn as nn

model = AutoModelForCausalLM.from_pretrained(
    "unsloth/Qwen2.5-Coder-1.5B-Instruct",
    torch_dtype=torch.float16, device_map="cuda",
)
tok = AutoTokenizer.from_pretrained("unsloth/Qwen2.5-Coder-1.5B-Instruct")

layers = model.model.layers
prelude = [layers[i] for i in range(0, 6)]
core    = [layers[i] for i in range(6, 18)]
coda    = [layers[i] for i in range(18, 28)]
model.model.layers = nn.ModuleList(prelude + core * 3 + coda)
model.config.num_hidden_layers = 52
if hasattr(model.config, "layer_types"):
    model.config.layer_types = ["full_attention"] * 52

peft_model = PeftModel.from_pretrained(model, "./loopcoder-v1-lora-canonical")
merged = peft_model.merge_and_unload()

# Deep-copy all 36 core entries: 6–41
m_layers = list(merged.model.layers)
for i in range(6, 42):
    m_layers[i] = copy.deepcopy(m_layers[i])
merged.model.layers = nn.ModuleList(m_layers)
merged.config.num_hidden_layers = 52
if hasattr(merged.config, "layer_types"):
    merged.config.layer_types = ["full_attention"] * 52
merged.save_pretrained("./loopcoder-v1-merged")
tok.save_pretrained("./loopcoder-v1-merged")
```

**Parity gate:**

```python
merged_score = run_prompts(merged, tok, "MERGED v1")
print("in-memory:", best_score, "merged:", merged_score)
assert merged_score >= best_score - 1, "merge regression >1 prompt; stop before benchmarking"
```

A one-prompt difference can come from 4-bit vs fp16. Anything larger means the merge is not equivalent.

### 4.6 Evaluation

- 5 prompts: ChatML, same as training.
- HumanEval: `--apply_chat_template`, `--limit 50`.
- MBPP: `--apply_chat_template`, `--num_fewshot 3`, `--limit 50`.
- Baseline: re-run the base model with the same template. The old 0.74/0.54 raw-prompt numbers are not directly comparable.

---

## 5. v2 — 7B distillation into the fixed loop

### 5.1 Teacher logits

Teacher: `Qwen2.5-Coder-7B-Instruct`, 4-bit. Student: v1 fixed loop.

Use 5,000–10,000 ChatML samples, `max_length=1024`.

Store **top-50** logits per token:

```text
values:  float16  [N, L, 50]
indices: int32    [N, L, 50]
```

Storage for 10K × 1024 × 50 ≈ **3 GB** values + indices, not 12 TB.

Full-vocab storage is forbidden:

```text
10K × 1024 × 152K × 2 B ≈ 3.1 TB
```

If disk is still tight, distill on 2–5K samples or run the teacher on the fly for a small subset. On-the-fly teacher + student may exceed T4 memory; measure before committing.

### 5.2 Loss

Remove `CE(teacher, labels)` — it is constant with respect to the student.

```python
import torch.nn.functional as F

T = 2.0
# student_logits: full [B, L, vocab]
log_q_full = F.log_softmax(student_logits / T, dim=-1)
log_q_topk = log_q_full.gather(-1, teacher_indices)
log_p_topk = F.log_softmax(teacher_values / T, dim=-1)

# Forward KL over the teacher's top-k. The teacher tail is ignored.
loss_kl = -(log_p_topk.exp() * (log_p_topk - log_q_topk)).sum(-1).mean() * (T ** 2)
loss = loss_kl + 0.25 * ce_student
```

Use `KL(teacher || student)` unless you have a specific reason for reverse KL. The old `0.5 KL(student||teacher)` was not justified.

### 5.3 Training

- Start from the v1 loop architecture and LoRA.
- 1000–1500 steps, LR `1e-4`, cosine, warmup 50.
- Batch 1, grad accum 16, max_length 1024, fp16, paged AdamW 8-bit.
- Evaluate 5 prompts every 100 steps; pick the best.
- Save canonical adapter; merge parity gate.

Do **not** add folding in v2. Distillation alone answers whether the 7B teacher helps.

---

## 6. v3 — Concertina fold + full core fine-tune

Only run this after v1/v2 has a passing parity gate and a measured baseline. Start v3 from the v2 distilled checkpoint, not from the base 1.5B model.

### 6.1 Architecture math (corrected)

Fold the 1.5B student's 28 layers into 14 blocks, group=2. Each block summarizes 2 adjacent layers.

Use all 14 blocks:

```text
Prelude:  blocks 0–3    (4 blocks = 8 layers)
Core:     blocks 4–9    (6 blocks = 12 layers) × 3 loops
Coda:     blocks 10–13  (4 blocks = 8 layers)
────────────────────────────────────────────────────────────
Stored:   14 blocks = 28 layers
Effective: 4 + 18 + 4 = 26 blocks = 52 layers
```

This is the only layout in this plan that matches **26 blocks / 52 layers** and uses every stored block. The old `prelude 2 + core 6 + coda 2` left 4 blocks unused.

Core fine-tune: blocks 4–9 = 6 blocks ≈ 643M params.

### 6.2 Fold initialization

The 7B teacher provides **logits only**. It does not initialize the 1.5B student.

For each block, keep layer 0 as the shared block and learn a rank-64 correction for layer 1 **per linear module**:

```python
def make_corrections(layer_a, layer_b, rank=64):
    # layer_a is shared; layer_b is the folded-away step
    corr = {}
    mods_b = dict(layer_b.named_modules())
    for name, mod_a in layer_a.named_modules():
        if not isinstance(mod_a, torch.nn.Linear):
            continue
        mod_b = mods_b[name]
        diff = (mod_b.weight.data.float() - mod_a.weight.data.float())
        U, S, V = torch.svd_lowrank(diff, q=rank)
        corr[name] = (U, S, V)  # A = U * sqrt(S), B = sqrt(S) * V.T
    return corr
```

Keep per-step RMSNorms. Do not use `layer.weight`; a transformer layer is a module with many linear weights.

Initialize correction gates at 0 so the folded model starts as the shared block.

### 6.3 Custom forward with input injection

A repeated `ModuleList` cannot inject `P`. Use a custom block stack with:

- `prelude`, `core`, `coda`, `n_loops`,
- per-step correction modules and gates,
- the loop update:

```text
P = prelude(x)
for t in range(n_loops):
    x = core(x + P)     # input injection
x = coda(x)
```

The custom stack must:

- accept `n_loops` as a runtime argument,
- work with HF `DynamicCache`,
- support gradient checkpointing,
- expose stable state-dict keys (`prelude.*`, `core.*`, `coda.*`).

Do not rebuild the layer list to change loop count. Variable-loop training sets `n_loops` per batch.

### 6.4 Full core fine-tune

- Load the student in **fp16**, not 4-bit, for the trainable core.
- Freeze prelude, coda, embeddings, LM head.
- Unfreeze core blocks 4–9, correction parameters, and gates.
- `paged_adamw_8bit`, gradient checkpointing, batch 1, grad accum 32.
- 3000 steps, LR `5e-5`, cosine, warmup 50.
- Loop schedule: 1→2→3 over the first 1500 steps; random 1–3 after step 1500. Inference default: 3.
- Save the **full model state dict**, not only a LoRA folder. If LoRA is used on top, merge it first and save the full model.

Memory warning: 1.5B fp16 (~3 GB) + 643M core grads/optimizer + activations is close to T4 limits. Use checkpointing, batch 1, and paged optimizer. If it OOMs, fall back to LoRA on the core and document that it is not full fine-tuning.

### 6.5 Merge and export

- Flatten the folded stack to a standard 52-layer HF model for inference.
- Deep-copy core layers **8–43** (8 prelude + 36 core + 8 coda).
- Merge corrections/gates into standard weights if possible. If not, GGUF export is not supported; do not claim it.
- Parity gate again: folded in-memory vs flattened merged, 5 prompts and logits.

---

## 7. Data strategy

| Stage | Data | Format | Size |
|---|---|---|---:|
| v1 | CodeAlpaca Python-filtered | ChatML | 3K |
| v2 | CodeAlpaca + github-code-clean | ChatML | 5–10K for teacher |
| v3 | CodeAlpaca + github-code-clean + Evol-Instruct + synthetic | ChatML | 40K |

Do not jump to 40K before v1 passes. Data volume was not the failure mode.

If GSM8K is a target, add math instruction data. Code-only data will not reliably lift GSM8K to 40–45%.

---

## 8. Evaluation protocol

For every candidate:

1. 5-prompt ChatML score.
2. Merge parity: merged vs in-memory.
3. HumanEval `--limit 50 --apply_chat_template`.
4. MBPP `--limit 50 --num_fewshot 3 --apply_chat_template`.
5. Only then export/push.

Baseline must use the same template. The old raw-prompt 74/54 numbers are a reference, not the comparison.

---

## 9. Common pitfalls, corrected

| Problem | Correct fix |
|---|---|
| OOM on T4 | batch 1, grad accum 16–32, checkpointing, fp16, paged optimizer |
| Loss NaN | grad clip 1.0, lower LR, validate top-k logits are finite |
| Loop divergence | input injection `Y_{t+1} = core(Y_t + P)`; fixed 3 loops in v1 |
| Merge breaks | fixed layout, canonical keys, parity gate, deep-copy all core copies |
| Missing adapter keys | drop duplicate core keys; load into the same layout |
| Full core updates lost | save full state dict, not only LoRA |
| 4-bit full fine-tune fails | load trainable core in fp16 |
| Training/eval mismatch | ChatML everywhere |
| Teacher logits huge | top-50 only |
| Teacher logits slow | budget 2–4 h for 10K, not 1 h |
| Session timeout | checkpoint every 100 steps to Drive; resume |
| GGUF with gates | per-token gates cannot be baked into standard weights; drop gates or add a custom runtime |

---

## 10. File structure

```text
project/
├── agent.md
├── data/
│   ├── train_chatml.jsonl
│   └── val_chatml.jsonl
├── teacher-logits-top50/
│   ├── shard-0000.safetensors
│   └── ...
├── loopcoder-v1-lora-canonical/
├── loopcoder-v1-merged/
├── loopcoder-v2-distilled-lora/
├── loopcoder-v2-merged/
├── loopcoder-v3-folded/
├── loopcoder-v3-final/
└── logs/
```

---

## 11. Execution checklist

### v1
- [ ] Build fixed 52-entry loop: 6 + 12×3 + 10
- [ ] Format 3K CodeAlpaca as ChatML
- [ ] Train 500 steps, LR 1e-4
- [ ] Evaluate checkpoints 100–500 on 5 prompts
- [ ] Canonical adapter export, no missing keys
- [ ] Merge fp16, deep-copy 6–41
- [ ] Parity gate: merged within 1 prompt of in-memory
- [ ] lm-eval with `--apply_chat_template`

### v2
- [ ] Cache top-50 teacher logits on 5–10K samples
- [ ] Distill 1000–1500 steps, KL + CE
- [ ] Evaluate/merge parity
- [ ] Compare v2 vs v1; stop if no gain

### v3
- [ ] Fold 28 layers into 14 blocks, 4/6/4 layout
- [ ] Per-module rank-64 corrections, gates=0
- [ ] Custom forward with input injection and `n_loops`
- [ ] Full core fine-tune in fp16, save full weights
- [ ] Flatten, deep-copy 8–43, parity gate
- [ ] Export only if standard HF weights are sufficient

---

## 12. References

1. Yang et al., *Looped Transformers Are Better at Learning Learning Algorithms*, ICLR 2024.
2. Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025.
3. Thinking Machines Lab, *Introducing Inkling 2 Mini*, Nov 2024.
4. Concertina — arXiv:2611.18113.
5. LoOPSD — arXiv:2610.18162.
6. LoopOPD — arXiv:2610.10623.

---

*Revised: v1 fixes the actual observed bottlenecks before adding teacher/fold complexity. Realistic budget: 20–25 h on T4, split across sessions.*
