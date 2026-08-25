# AlphaZero-Style Self-Play Reinforcement Learning Agent for Connect-4

A from-scratch implementation of the AlphaZero algorithm (Silver et al., 2017/2018) applied to Connect-4, combining Monte Carlo Tree Search (MCTS) guided by a deep residual policy-value network, self-play data generation, and gated network promotion.

---

## 1. Overview

The system learns to play Connect-4 with **zero human game data** — purely through self-play, where a neural network's predictions guide a tree search, and the outcomes of self-played games are used to train that same network. This creates a closed improvement loop:

```
best_net --guides--> MCTS self-play --generates--> training data
   ^                                                      |
   |                                                      v
   +---------- promotion gate <---- evaluation <---- trained candidate net
```

- **Game:** Connect-4, 6 rows × 7 columns
- **Framework:** PyTorch
- **Training duration:** 200 iterations
- **Result:** 131 network promotions, total loss reduced from 1.46 → 1.09

---

## 2. Architecture

### 2.1 Board Representation

Each board state is encoded as a `(2, 6, 7)` tensor from the **current player's perspective** (not absolute player 1/2), which lets the same network evaluate positions regardless of who moves first:

| Plane | Content |
|---|---|
| 0 | Current player's pieces (binary) |
| 1 | Opponent's pieces (binary) |

### 2.2 Neural Network — `PolicyValueNet`

A residual convolutional network with two heads, following the AlphaZero design pattern:

**Backbone:**
- Input conv: `2 → 64` channels, 3×3 kernel, BatchNorm, ReLU
- **6 residual blocks**, each: `Conv3x3 → BN → ReLU → Conv3x3 → BN → (+skip) → ReLU`

**Policy head:**
- 1×1 conv → 2 channels
- Flatten → Linear(`2×6×7 → 7`)
- Output: logits over 7 columns

**Value head:**
- 1×1 conv → 1 channel
- Flatten → Linear(`6×7 → 64`) → ReLU → Linear(`64 → 1`) → `tanh`
- Output: scalar in `[-1, 1]`, current player's win probability estimate

**Config:**
| Hyperparameter | Value |
|---|---|
| Hidden channels | 64 |
| Residual blocks | 6 |
| Input channels | 2 |

### 2.3 Illegal Move Masking

Raw policy logits are masked before softmax by setting illegal-column logits to `-1e9`, ensuring the network never assigns probability mass to full columns:

```
masked_logit[a] = logit[a]      if column a is legal
masked_logit[a] = -1e9          if column a is full
π = softmax(masked_logits)
```

---

## 3. Monte Carlo Tree Search (MCTS)

Each move during self-play is chosen by running MCTS with the current network guiding node selection and evaluation.

### 3.1 Selection — PUCT Formula

At each internal node, the child maximizing the **PUCT** (Predictor + UCB for Trees) score is selected:

```
PUCT(s, a) = Q(s, a) + c_puct · P(s, a) · √(N(s)) / (1 + N(s, a))
```

Where:
- `Q(s, a)` — mean action value (backed-up value average)
- `P(s, a)` — prior probability from the network's policy head
- `N(s)` — parent visit count
- `N(s, a)` — child (edge) visit count
- `c_puct = 1.5` — exploration constant

### 3.2 Expansion & Evaluation

Leaf nodes are expanded using the network's policy priors; the value head's scalar output is used directly as the leaf's estimated value (no rollout, unlike classic MCTS).

### 3.3 Backup

The value is propagated up the tree, **flipping sign at each level** since perspective alternates between players:

```
v_parent = -v_child
```

### 3.4 Root Exploration Noise

Dirichlet noise is added to the root's priors on the first simulation to encourage exploration during self-play:

```
P(s, a) = (1 - ε) · P_net(s, a) + ε · η_a,   η ~ Dir(α)
```

| Parameter | Value |
|---|---|
| α (Dirichlet alpha) | 0.30 |
| ε (noise weight) | 0.25 |
| Simulations per move | 200 |

### 3.5 Move Selection — Visit-Count Policy

After search, the move policy is derived from visit counts (not raw network priors), which is the actual AlphaZero training target:

```
π(a) = N(s, a)^(1/τ) / Σ_b N(s, b)^(1/τ)
```

**Temperature schedule (τ):**
| Move number | τ | Effect |
|---|---|---|
| 0–9 (opening) | 1.0 | Exploratory, stochastic |
| 10+ | 0.20 | Near-deterministic, exploit best line |

---

## 4. Self-Play Pipeline

1. **Parallel game generation:** 32 games run simultaneously; at each ply, one MCTS root is built per active game and evaluated in a single **batched** network forward pass (for GPU efficiency).
2. **Recording:** for every move, `(board, visit-count policy π, player-to-move)` is stored.
3. **Value labeling:** once a game ends, the terminal result is propagated back to every recorded step from that mover's perspective:

```
value(step) =  0   if draw
value(step) =  1   if step.to_play == winner
value(step) = -1   otherwise
```

4. **Data augmentation:** Connect-4 boards are symmetric about the vertical axis, so every position is **mirrored horizontally**, doubling the dataset (board flipped, policy vector reversed).

---

## 5. Training

### 5.1 Loss Function

The network is trained on `(state, π_target, z_target)` triples sampled from a replay buffer, minimizing a combined loss (identical in spirit to AlphaZero's original objective):

```
L = λ_policy · L_policy + λ_value · L_value + λ_L2 · L_L2
```

**Policy loss** — cross-entropy between MCTS visit policy and network policy:
```
L_policy = -mean( Σ_a π_target(a) · log(P_net(a)) )
```

**Value loss** — mean squared error between predicted and actual game outcome:
```
L_value = mean( (v_pred - z_target)^2 )
```

**L2 regularization:**
```
L_L2 = Σ_θ θ²
```

**Loss weights:**
| Term | Weight |
|---|---|
| Policy | 1.0 |
| Value | 1.0 |
| L2 | 1e-5 |

### 5.2 Optimization

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 3e-4 |
| Min learning rate (cosine floor) | 3e-5 |
| LR schedule | CosineAnnealingLR (T_max=200) |
| Batch size | 256 |
| Gradient clipping | max norm 1.0 |
| Training steps / iteration | 120 |
| Weight decay | 0.0 (L2 handled manually in loss) |

### 5.3 Replay Buffer

- Capacity: **300,000** positions (FIFO, oldest dropped when exceeded)
- Sampling: uniform random minibatches each training step (with replacement if buffer < batch size)

---

## 6. Evaluation & Promotion Gate

After each training iteration, the freshly trained network ("candidate") is evaluated head-to-head against the current **best network** using **greedy (argmax policy) play**, no MCTS:

```
win_rate = wins / (wins + losses)     [draws excluded]
score_rate = (wins + 0.5 · draws) / total_games
```

- **Matches per evaluation:** 50, with alternating starting player to remove first-move bias
- **Promotion threshold:** `win_rate ≥ 0.55`
- If promoted: `best_net.load_state_dict(candidate_net.state_dict())` — the candidate becomes the new self-play generator

Additionally, a separate **sanity benchmark vs. a uniform-random agent** is run every iteration (50 matches) purely as a diagnostic signal — it does not affect training or promotion.

---

## 7. Models Used / Produced

| Artifact | Purpose |
|---|---|
| `net` | Actively trained candidate network |
| `best_net` | Frozen network used to generate self-play data; only updated on promotion |
| `checkpoints/latest.pt` | Saved every iteration (both net & best_net state) |
| `checkpoints/periodic/net_iter_XXXXX.pt` | Full history snapshot per iteration |
| `checkpoints/best.pt` | Overwritten only on a successful promotion |

---

## 8. Results (200 Iterations)

### 8.1 Training Loss

![Training Loss](assets/training_losses.png)

| Metric | Start (iter 0) | Peak | End (iter 200) |
|---|---|---|---|
| Total loss | ~1.46 | ~1.60 (iter ~10) | **~1.09** |
| Policy loss | ~1.27 | ~1.33 (iter ~10) | **~0.86** |
| Value loss | ~0.19 | ~0.31 (iter ~70) | **~0.22** |

Policy and total loss decline steadily after an early bump (expected — the policy target sharpens as MCTS improves and the buffer fills with better games). Value loss rises before slowly declining, consistent with the network initially predicting near-zero value everywhere before learning to differentiate winning/losing lines.

### 8.2 Promotions

![Promotions](assets/promotions.png)

- **131 total promotions out of 200 iterations** (~65.5% of iterations produced a strictly stronger network by the gating criterion)
- Promotion rate is roughly linear across training, indicating consistent, non-stalling improvement of the candidate relative to its immediate predecessor

### 8.3 Evaluation Win Rate

![Win Rate](assets/win_rate.png)

- **Vs. best network:** highly volatile per-iteration (0–100%, expected with only 50 games), but the 10-iteration rolling mean trends from ~0.10 early on up to **0.90–1.00** by the final iterations
- **Vs. random baseline:** stays low throughout (roughly 0–10% smoothed), without a clear upward trend

> ⚠️ **Note on the random-baseline result:** a network that reliably beats its recent past self ~90%+ of the time would normally be expected to also dominate a random opponent. The flat/low win rate here vs. random is inconsistent with that and is worth investigating — likely candidates are the small 50-game sample size, greedy (no-MCTS) evaluation being brittle, or the policy converging toward narrow, best-net-specific counter-play rather than generally strong Connect-4 play. This is flagged as an open diagnostic item rather than a finalized result.

### 8.4 Combined Dashboard

![Training Summary](assets/training_summary.png)

- **Replay buffer** grows linearly and saturates at its 300,000-position cap around iteration ~130
- **Average game length** fluctuates around 31–37 moves/game with no strong long-term trend
- **Self-play outcome balance** (player 1 vs. player 2 vs. draws) is logged per iteration in `training_history.csv`

---

## 9. Output Artifacts

| File | Contents |
|---|---|
| `training_results/training_log.jsonl` | Append-only, one JSON record per iteration |
| `training_results/training_history.json` | Full structured history |
| `training_results/training_history.csv` | Flattened tabular version (losses, win rates, promotions) |
| `training_results/plots/training_summary.png` | 2×2 dashboard (loss, win rate, buffer, promotions) |
| `training_results/plots/training_losses.png` | Standalone loss curve |
| `training_results/plots/win_rate.png` | Standalone evaluation curve |
| `training_results/plots/promotions.png` | Standalone cumulative promotions curve |
| `training_results/checkpoints/` | Model weights (latest, periodic, best) |

---

## 10. Key Formulas Reference

| Concept | Formula |
|---|---|
| PUCT selection | `Q(s,a) + c_puct · P(s,a) · √N(s) / (1 + N(s,a))` |
| Value backup | `v_parent = -v_child` (perspective flip per ply) |
| Terminal value | `+1` win, `-1` loss, `0` draw (from mover's perspective) |
| Dirichlet noise | `P' = (1-ε)P + ε·η`, `η ~ Dir(α)` |
| Visit-count policy | `π(a) = N(a)^(1/τ) / Σ_b N(b)^(1/τ)` |
| Policy loss | `-mean(Σ_a π_target(a) log P_net(a))` |
| Value loss | `mean((v_pred - z)²)` |
| Total loss | `λ_p·L_policy + λ_v·L_value + λ_L2·L_L2` |
| Win rate | `wins / (wins + losses)` |
| Score rate | `(wins + 0.5·draws) / total_games` |

---

## 11. Known Limitations / Next Steps

- Random-baseline win rate does not corroborate the strong vs-best-network win rate — recommend re-running evaluation with MCTS-guided play (not just greedy) and a larger match count to reduce noise.
- No opening-book or endgame solver comparison to measure true playing strength (e.g., against known-optimal Connect-4 play).
- Value loss increase mid-training warrants a learning-rate or value-loss-weight sensitivity check.
