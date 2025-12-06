# TRM-ATT Harness for ARC-AGI

This repo is a small, single-GPU-friendly harness for training and evaluating **Tiny Recursive Models with Attention (TRM-ATT)** on **ARC-AGI**-style grid puzzles. The whole point is to make **ablations easy**: change one knob in config, rerun, compare curves.

## TinyRecursiveModel

TRM is a tiny Transformer that you run **over and over** (same weights each time). Each “step” refines:

- a scratchpad-like hidden state `z`
- a current guess for the output grid `y`

So instead of “one forward pass solves the puzzle”, TRM is “make a guess, update state, improve guess, repeat”.

Many configs also include a **halting head** that tries to learn “I’m done” vs “keep thinking”. In practice, halting can become confident even when the puzzle isn’t solved.

## What the harness does

- Turns ARC tasks into token sequences (grids + delimiters + markers + puzzle ids)
- Trains TRM-ATT (and variants) with mixed precision on one GPU
- Evaluates both token metrics and ARC puzzle metrics
- Logs everything to W&B so you can overlay runs cleanly

## Key configs (ablations)

- recursion / depth knobs (how many times the tiny core is applied)
- halting behavior (learned halting vs always run full steps)
- EMA on/off (exponential moving average weights)
- architecture variant (recursive TRM vs direct predictor baseline; attention vs mixer)

The harness is intentionally config-driven so you can do “only one change” comparisons without touching code.

## The eval cap

Evaluation can dominate runtime. Use `eval_max_batches` to cap evaluation batches so you don’t accidentally spend hours per eval like I did.

## Example calls (tmux queue + experiment runner)

These are the exact scripts used to launch and queue the ARC experiments in a tmux session.

### 1) Launch a tmux session that queues the ARC experiments

```bash
# Start the queue in a tmux session (default name: arc_trm)
./scripts/start_tmux_queue.sh

# Or pick your own tmux session name
./scripts/start_tmux_queue.sh cs230_arc_queue

# Attach to watch logs
tmux attach -t cs230_arc_queue
```

### 2) Queue a suite of preset runs (attention/direct/noema/shallow/mlp)
```bash
# Run the full schedule as written
./scripts/queue_arc_experiments.sh

# Override schedule-wide defaults (example: faster iteration)
EPOCHS=5000 GLOBAL_BATCH_SIZE=64 EVAL_INTERVAL=1000 \
  WANDB_PROJECT=cs230-trm-arc \
  ./scripts/queue_arc_experiments.sh
```

### 3) Run a single experiment with presets + low-level overrides

```bash
# Hero TRM-ATT on ARC-1
./scripts/run_arc.sh --preset trm_att_arc1 --run-name cs230_trm_att_arc1_g5

# Direct baseline (fast, no recursion)
./scripts/run_arc.sh --preset direct_arc1 --run-name cs230_direct_arc1_g5

# Shallow recursion (cheaper depth)
./scripts/run_arc.sh --preset trm_att_arc1_shallow --run-name cs230_trm_att_arc1_shallow_g5

# Disable EMA + adjust eval cap / batch / epochs via env
EVAL_MAX_BATCHES=100 EPOCHS=10000 GLOBAL_BATCH_SIZE=64 \
  ./scripts/run_arc.sh --preset trm_att_arc1_noema --run-name cs230_trm_att_arc1_noema_g5
```

## References

This project is built on top of the **Tiny Recursive Models (TRM)** codebase by **Jolicoeur-Martineau et al.** (the TRM-ATT paper). Our fork adds a **configuration-driven ARC harness**: presets, single-GPU defaults, consistent logging, and scripts to queue/overlay ablations cleanly.

(TRM):
- https://github.com/SamsungSAILMontreal/TinyRecursiveModels
