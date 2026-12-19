# chat_align

Chat with [Open-Reasoner-Zero-7B](https://huggingface.co/Open-Reasoner-Zero/Open-Reasoner-Zero-7B) on one 11 GB
GPU. For every message the model writes several replies in parallel, scores them itself, takes one
[InfoNCA](https://arxiv.org/abs/2402.05369) step on its QLoRA weights, and continues with the best reply.

```
uv run chat.py                      # checkpoints/default
uv run chat.py --id physics -n 8 -k 40 -p 0.9 -t 0.8
```

The first run downloads the model (4.7 GB) and llama.cpp, and compiles GPU kernels for a few minutes. Later
starts take seconds. Windows and an NVIDIA GPU are required.

| Key | |
|---|---|
| Enter | newline |
| Ctrl-Enter | send (Ctrl-J or Alt-Enter where the terminal cannot tell Ctrl-Enter from Enter) |
| Ctrl-O | switch between the active context and the full transcript |
| PgUp, PgDn, wheel | scroll (hold Shift to select text with the mouse) |
| Ctrl-C | stop the reply and take the message back, or quit |

| Option | Default | |
|---|---|---|
| `-n`, `--choices` | 6 | parallel replies; 1 turns scoring and training off |
| `-k`, `--top-k` | 64 | 0 for no limit |
| `-p`, `--top-p` | 0.95 | |
| `-t`, `--temperature` | 1.0 | |
| `--id` | `default` | subdirectory of `checkpoints/` |
| `--lr` | 5e-5 | learning rate of the one Adam step per reply |
| `--alpha` | 1.0 | reward temperature: lower favors the top-scored reply more |
| `--max-tokens` | 4096 | longest reply; shrinks by itself as the context fills |

`checkpoints/<id>/` holds `adapter.gguf` (the LoRA, which other llama.cpp programs can load too), `optimizer.pt`,
`context.json` (what the model sees) and `transcript.jsonl` (everything, with all candidates, scores and
judgements).

## Editing the context

The first prompt tells the model about its one tool:

```
<replace><pattern>REGEX</pattern><with>NEW TEXT</with></replace>
```

It has to be outside `<think>` and `<answer>`, normally between the two. Inside them it is plain text, so the model
can think about an edit without making it.

The regex runs over the text from the first through the latest user turn, with `.` matching newlines and `^`/`$`
matching at lines. The reply being written is not searched. The model sees the outcome and goes on. An edit is
refused, and changes nothing, if any match touches the first or the latest user turn, or if the result would not
be alternating, well-formed turns. A whole `<think>...</think>` block may be removed; nothing removes one
automatically.

When asking for an edit, mind that your own message is a protected turn: a plain `<think>.*?</think>` quoted in it
matches there and is refused. This form only matches real replies:

```
<replace><pattern>(?<=^Assistant: )<think>.*?</think>\s*</pattern><with></with></replace>
```

## How it works

`engine.py` runs llama.cpp's CUDA build in this process: one shared prompt cache, all replies in one batch, sampling
on the GPU. `train.py` wraps llama.cpp's own quantized weights, prompt cache and LoRA tensors as torch tensors and
trains on them in place, so there is one copy of the weights and nothing to reload. The cache is rebuilt after each
step, while you read and type.

- Gradients flow through the replies and the last 1024 prompt tokens. Anything earlier is treated as constant.
- The InfoNCA reference distribution is the current model, because that is what the replies were sampled from.
- Identical replies count once. If no scores differ there is nothing to learn, and the step is skipped.

Tests: `uv run pytest`. They need no GPU.
