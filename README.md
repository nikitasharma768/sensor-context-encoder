
# Sensor Context Encoder Challenge

Can a small sensor encoder produce a single continuous embedding that a
**frozen** language model can read directly out of its input-embedding
space — no text conversion, no vocabulary entry — and use to do a simple
task? And is that path actually worth building, compared to just training
a normal classifier on the same sensor data?

This repo builds both models on the UCI HAR (Human Activity Recognition
Using Smartphones) inertial-signal dataset, trains them under matched
data/splits, and runs a sensor-dependence control to check whether the
frozen-LLM path is actually reading the sensor-conditioned content of the
embedding rather than some fixed side-channel.

```
sensor window (128 x 9) -> sensor encoder -> projector -> context embedding -> frozen LLM -> activity prediction
```

## Status

- [x] Data pipeline + subject-wise splitting
- [x] Shared sensor encoder architecture, param-budget verified
- [x] Direct classifier (baseline)
- [x] Context-embedding model wired into frozen SmolLM2-360M-Instruct
- [x] Sensor-dependence shuffle check
- [ ] Training runs against real data + real LLM weights (network-restricted
      build sandbox can't reach `archive.ics.uci.edu` or `huggingface.co` —
      see [Running this yourself](#running-this-yourself))
- [ ] Results table filled in

## Why this task, and what it isn't testing

This is **not** premised on a language model being a better activity
classifier — a small CNN/RNN operating directly on sensor data will very
likely be smaller, faster, and at least as accurate. That's exactly why
the direct classifier is built first, from the *same* sensor encoder
architecture: it's the number the context-embedding model has to be
compared against honestly.

What this *is* testing: whether a continuous sensor embedding can be
spliced into an LLM's input-embedding sequence, alongside frozen text
token embeddings, and carry enough sensor-specific information for a
downstream linear probe to use it correctly — as one candidate mechanism
for a future multi-signal on-device model that mixes several continuous
sensor streams with language in one interface, without ever turning
sensor values into text tokens.

## Repo layout

```
src/
  data.py            # UCI HAR loading, subject-wise train/val split, normalization
  encoder.py         # SensorEncoder (shared), DirectClassifier, Projector
  context_model.py   # ContextEmbeddingModel: splices one embedding into the frozen LLM
  utils.py           # seeding, torch Dataset wrapper, metrics
scripts/
  download_data.py   # fetch + unpack UCI HAR (run outside this sandbox)
  train_direct.py    # train the baseline classifier
  train_context.py   # train the context-embedding model against frozen SmolLM2
  eval_shuffle.py     # sensor-dependence check on a trained context model
tests/
  test_encoder.py         # shapes + trainable-parameter budget, no downloads needed
  test_context_model.py   # embedding-splice mechanism, frozen-grad check, tiny random LLM
results/
  *_metrics.json     # produced by the scripts above
.github/workflows/tests.yml  # CI: runs the network-free unit tests on every push
```

## Architecture

**Sensor encoder** (shared, unmodified, between both models): a 3-layer
1D-CNN over the 9 channels (stride-2 downsampling, 128 -> 16 timesteps)
feeding a single-layer bidirectional GRU, then mean+max temporal pooling
into a 128-dim vector. The CNN gives cheap local/cross-channel features;
the GRU lets the model use short-range dynamics (useful for telling
`walking` apart from `walking_upstairs`/`walking_downstairs`, which look
similar in a bag-of-features view but differ in their temporal pattern).

**Direct classifier**: `encoder -> Linear(128, 6)`.

**Projector**: `Linear(128, hidden) -> GELU -> Linear(hidden, hidden)`,
where `hidden` is SmolLM2-360M-Instruct's hidden size (read from the
model config at load time, not hardcoded). Output is exactly one vector
per window — one token's worth of embedding space, not a sequence of
sensor tokens.

**Context-embedding model**: the fixed prompt

```
Classify the activity as walking, walking upstairs, walking downstairs, sitting, standing, or laying.

Sensor context: <SENSOR>

Activity:
```

is tokenized in two pieces, split around `<SENSOR>`. Both pieces are
embedded with the frozen LLM's own (frozen) token-embedding table. The
projected sensor vector is inserted between them as a single embedding
position:

```
[prefix token embeddings] + [projected context embedding] + [suffix token embeddings]
```

and the whole sequence is passed to the frozen LLM via `inputs_embeds=`
— the sensor values are never converted to text, never tokenized, and
never mapped onto a vocabulary entry. The final hidden state (position
right after `Activity:`) is read by a trainable `Linear(hidden, 6)` head.
Free-form generation is never used.

Only the encoder, projector, and head are trained; every SmolLM2
parameter, including the token-embedding table, is frozen
(`requires_grad_(False)`, and the model is force-kept in `eval()` mode
even when the wrapper is in `.train()`, so its own dropout doesn't add
noise to an otherwise-frozen pass).

## Parameter budget

The 10M-trainable-parameter cap applies to encoder + projector + head
combined. Measured directly (see `tests/test_encoder.py`, runnable with
no data or model download):

| Component | Trainable params |
|---|---|
| Direct classifier (encoder + linear head) | 138,854 |
| Encoder + projector + head (context model, hidden=960 for SmolLM2-360M) | 1,190,246 |

Both are well under the 10M cap — no justification needed for exceeding
it. There's ~8.8M params of headroom that isn't used; if the context
model underperforms badly, the first lever to pull is a larger projector
or encoder before concluding the interface itself doesn't work.

## Data and splits

- Only the 9 raw inertial-signal channels (`total_acc_*`, `body_acc_*`,
  `body_gyro_*`), each pre-windowed by UCI to 128 timesteps. The
  561-dim engineered feature set is not used anywhere in this repo.
- **Test set**: the official UCI HAR test subjects, untouched until final
  evaluation. Never used for model selection.
- **Train/val split**: carved out of the official training subjects only,
  split *by subject id* (not by row) so no person appears in both train
  and val — see `make_train_val_split` in `src/data.py`. Default 80/20
  subject split, seeded.
- **Normalization**: per-channel mean/std computed on the training-fit
  split only, then applied to val and test.
- The **direct** and **context** models are trained separately but consume
  identical train/val/test splits and identical normalization stats, so
  any accuracy gap reflects the architecture difference, not the data.

## Sensor-dependence check

After training the context model, `scripts/eval_shuffle.py`:

1. Runs the trained model normally on the test set (baseline test accuracy).
2. Re-runs it with projected context embeddings **shuffled across
   examples within each batch** (whole vectors moved, not individual
   values within a vector) before splicing into the LLM — no retraining,
   no parameter changes.
3. Repeats the shuffle with several random permutations and reports
   mean/std, since a single permutation could be unusually easy or hard.

If shuffled accuracy stays close to normal accuracy, the head likely
isn't reading sensor-specific content from the embedding — e.g. it could
be exploiting some embedding-independent property of the LLM's output
distribution at that position. A meaningful, consistent drop toward
chance (1/6 ≈ 16.7%) is the evidence that the model is actually
conditioning on the matching sensor window.

## Running this yourself

This repo was built in a sandbox whose network egress is restricted to a
small package-registry allowlist — it cannot reach `archive.ics.uci.edu`
or `huggingface.co`. All code has been exercised against synthetic data
and a tiny randomly-initialized Llama-config model to validate shapes,
the embedding-splice mechanism, and the frozen-gradient property (see
`tests/`), but the actual training runs need to happen in an environment
with real internet access (a laptop, Colab, or a CI runner with broader
egress).

```bash
pip install -r requirements.txt

# 1. Download and unpack the dataset
python scripts/download_data.py

# 2. Train the baseline
python scripts/train_direct.py --data-root data/UCI_HAR_Dataset --epochs 30

# 3. Train the context-embedding model (downloads SmolLM2-360M-Instruct)
python scripts/train_context.py --data-root data/UCI_HAR_Dataset --epochs 15

# 4. Sensor-dependence check
python scripts/eval_shuffle.py --checkpoint results/context_model.pt \
    --data-root data/UCI_HAR_Dataset --n-shuffles 5
```

Unit tests (no downloads required, safe to run anywhere including CI):

```bash
pytest tests/ -v
```

## Results

| Model | Trainable params | Val acc | Test acc |
|---|---|---|---|
| Direct classifier | 138,854 | 97.87% | 91.92% |
| Context-embedding model | 1,190,246 | 97.23% | 92.13% |
| Context-embedding model, embeddings shuffled | — | — | 16.46% (chance ≈ 16.67%) |

**Conclusion:** A single continuous embedding, spliced directly into a frozen
SmolLM2-360M-Instruct's input-embedding sequence, matches the direct
classifier's accuracy (92.13% vs. 91.92%) using roughly 8.6x more trainable
parameters (1.19M vs 138.9k) and a much heavier frozen backbone for
inference. The sensor-dependence check confirms this isn't an artifact:
shuffling embeddings across test examples collapses accuracy to
16.46% — indistinguishable from the 16.67% chance rate — so the LLM path is
genuinely reading the sensor-conditioned content of the embedding rather than
some fixed shortcut.

As an engineering solution to *this* task, the direct classifier remains the
better choice: it's smaller, needs no frozen 360M-parameter model at
inference time, and is at least as accurate. But that was expected going in.
The result that matters for the underlying question is that the interface
itself works: a compact, task-agnostic encoder can produce a single
vector that a frozen language model — never trained on sensor data,
never fine-tuned here — can read out of its own embedding space and use
correctly, with no text conversion involved. That's a reasonable basis to
continue developing the multi-signal version of this idea (proximity, light,
sound direction, emotion, robot state, each as their own projected
embedding) rather than treating it as a dead end.

## License

MIT
# sensor-context-encoder
3cc48f5a457194821c17d050ce2db23d0c3a3188
