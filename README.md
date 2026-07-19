# Jane Street Drop-a-Net

This repository is a minimal, runnable package for recovering the order of the
shuffled Drop-a-Net residual network from only:

- `pieces/`: shuffled `torch.nn.Linear` state dicts
- `historical_data.csv`: the historical measurements and the target column

The package does not include data, model pieces, checkpoints, or generated
artifacts.

## Layout

```text
pipeline.py          # end-to-end recovery driver
pipeline_helpers.py  # pipeline I/O and front-training launch helpers
network.py           # complete-network loading and evaluation
data_io.py           # shared pieces/CSV/device helpers

recover_back/
  back.py        # recover the back-piece order from parameter geometry

train_front/
  data.py        # load front/back pieces for fixed-back training
  model.py       # soft permutation network
  assignment.py  # convert probability matrix to hard front order
  trainer.py     # REINFORCE training loop
  train.py       # train the front soft permutation

refine_order/
  evaluate.py    # batched MSE kernels
  state.py       # shared search context and CSV helpers
  ops.py         # permutation, swap, and move operations
  simple.py      # single-stage local searches
  cascade.py     # multi-stage candidate cascades
  iterative.py   # repeated block move/swap cleanup

run.sh           # run the full pipeline
```

## Problem

The original network has 48 residual blocks and one final linear layer:

```python
x = x + out(relu(inp(x)))
y = last(x)
```

Each `inp` piece has shape `(96, 48)`, each `out` piece has shape `(48, 96)`,
and the last layer has shape `(1, 48)`.  The pieces are known, but the block
order and the `inp`/`out` pairing are shuffled.

## Method

1. Split `pieces/` by tensor shape into front pieces, back pieces, and the last
   layer.

2. Recover the back order from parameter geometry.  The key observation is that
   adjacent residual blocks leave a strong directional signal in the back-layer
   biases and weights.  `recover_back/back.py` builds that transition score and solves a
   path through all 48 back pieces.

3. Freeze the recovered back order.  The front side is then represented as a
   trainable 48 by 48 soft permutation logits matrix.  All actual front weights,
   back weights, and the output layer stay frozen.

4. Train the front permutation on `historical_data.csv` with target column
   `pred`.  In policy mode, `train_front/train.py` samples full front permutations
   without replacement, runs the frozen network, computes MSE, and applies a
   REINFORCE-style score-function update to the logits.  Lower-MSE sampled
   permutations increase their log probability; higher-MSE permutations reduce
   it.

5. Convert the learned probability matrix to a hard assignment.  The initial
   front order is usually close but not perfect, so the pipeline evaluates local
   discrete neighborhoods by historical-data MSE.

6. Refine the hard order with deterministic search:

   - two front swaps
   - one front swap scan
   - permutation of suspicious positions
   - local window permutation
   - whole-block swaps and moves
   - iterative block move/swap cleanup

7. Re-evaluate the final complete network on the full CSV.  The final artifacts
   are `final_order.json` and `final_sequence.csv`.

## Inputs

Expected local layout:

```text
janestreet-drop-a-net/
  pieces/
    piece_*.pth
  historical_data.csv
```

The CSV must contain 48 `measurement_*` columns.  The validated reproduction
uses `--target-column pred`.

## Run

```bash
python pipeline.py \
  --pieces-dir pieces \
  --csv-path historical_data.csv \
  --target-column pred \
  --device auto \
  --epochs 900 \
  --output-dir runs/recovery
```

Or use the wrapper script:

```bash
OUTPUT_DIR=runs/recovery \
EPOCHS=900 \
DEVICE=cuda \
TARGET_COLUMN=pred \
./run.sh
```

## Outputs

The main output directory contains:

- `back_order.json`: recovered back order from the back step
- `train_front/summary.json`: learned front assignment from soft permutation training
- numbered intermediate `*_sequence.csv` files after accepted search steps
- `final_order.json`: final front/back order and final MSE
- `final_sequence.csv`: final order in CSV form
