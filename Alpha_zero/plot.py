import json
import matplotlib.pyplot as plt

records = []
with open("training_log.jsonl") as f:
    for line in f:
        records.append(json.loads(line))

iterations = [r['iteration'] for r in records]
win_rates = [r['win_rate'] for r in records]
promoted = [r['promoted'] for r in records]

# losses is a list per iteration (one entry per epoch) — take mean of last epoch's total loss
total_loss = [r['losses'][-1]['total'] for r in records]
policy_loss = [r['losses'][-1]['policy'] for r in records]
value_loss = [r['losses'][-1]['value'] for r in records]

fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

axes[0].plot(iterations, total_loss, label='total')
axes[0].plot(iterations, policy_loss, label='policy')
axes[0].plot(iterations, value_loss, label='value')
axes[0].set_ylabel("loss")
axes[0].legend()
axes[0].set_title("Training loss per iteration")

axes[1].plot(iterations, win_rates, marker='o', markersize=3)
axes[1].axhline(0.55, color='red', linestyle='--', label='promotion threshold')
axes[1].set_ylabel("win rate vs best_net")
axes[1].legend()

promoted_iters = [i for i, p in zip(iterations, promoted) if p]
axes[2].scatter(promoted_iters, [1]*len(promoted_iters), marker='^', color='green')
axes[2].set_yticks([])
axes[2].set_xlabel("iteration")
axes[2].set_title(f"Promotions ({len(promoted_iters)} total)")

plt.tight_layout()
plt.savefig("training_curves.png")
print(f"Saved plot with {len(records)} iterations, {len(promoted_iters)} promotions")
print(f"Latest total loss: {total_loss[-1]:.3f}, latest win_rate: {win_rates[-1]:.3f}")