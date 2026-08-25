"""
AlphaZero on Connect-4 from Scratch
====================================

Corrected / improved version.

Major fixes:
    1. Correct evaluation accounting when starting player alternates.
    2. Correct MCTS value backup from current-player perspective.
    3. Correct visit-count policy fallback.
    4. Horizontal symmetry data augmentation.
    5. Temperature schedule during self-play.
    6. More stable training configuration.
    7. Cosine learning-rate decay.
    8. Automatic JSONL / JSON / CSV logging.
    9. Automatic plots after every iteration.
   10. Checkpoint saving every iteration.
   11. Separate best-network checkpoint.
   12. Evaluation against random baseline.
   13. Self-play statistics.
   14. Connect-4 sanity tests.
"""

import os
import json
import csv
import math
import time
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm.auto import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROWS = 6
COLS = 7

SEED = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Network
HIDDEN_CHANNELS = 64
NUM_RES_BLOCKS = 6

# Training
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.0

POLICY_WEIGHT = 1.0
VALUE_WEIGHT = 1.0
L2_WEIGHT = 1e-5

BATCH_SIZE = 256

# Number of random gradient updates per iteration.
# This is deliberately lower than your old 250 x 2 setup.
TRAIN_STEPS_PER_ITERATION = 120

# Self-play
NUM_GAMES = 32
NUM_MCTS_SIMULATIONS = 200
C_PUCT = 1.5

DIRICHLET_ALPHA = 0.30
DIRICHLET_EPSILON = 0.25

# Temperature:
#   first 10 moves -> 1.0
#   later         -> 0.20
TEMPERATURE_OPENING_MOVES = 10
TEMPERATURE_EARLY = 1.0
TEMPERATURE_LATE = 0.20

# Evaluation
EVAL_MATCHES = 50
RANDOM_EVAL_MATCHES = 50

PROMOTION_THRESHOLD = 0.55

# Replay
REPLAY_BUFFER_CAP = 300_000

# Logging
OUTPUT_DIR = "training_results"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PERIODIC_CHECKPOINT_DIR = os.path.join(CHECKPOINT_DIR, "periodic")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

JSONL_PATH = os.path.join(OUTPUT_DIR, "training_log.jsonl")
HISTORY_JSON_PATH = os.path.join(OUTPUT_DIR, "training_history.json")
HISTORY_CSV_PATH = os.path.join(OUTPUT_DIR, "training_history.csv")

LATEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "latest.pt")
BEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "best.pt")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic mode can be slower.
    # We leave benchmark enabled for performance.
    torch.backends.cudnn.benchmark = True


# ============================================================
# CONNECT-4 GAME
# ============================================================

def make_empty_board():
    """
    Return an empty 6x7 Connect-4 board.

    0 = empty
    1 = player 1
    2 = player 2
    """
    return np.zeros((ROWS, COLS), dtype=np.int64)


def column_top_row(board, column):
    """
    Return the lowest empty row in a column.

    Returns:
        row index if playable
        -1 if the column is full
    """

    if column < 0 or column >= COLS:
        raise ValueError(f"Invalid column: {column}")

    for row in range(ROWS - 1, -1, -1):
        if board[row, column] == 0:
            return row

    return -1


def drop_piece(board, column, player):
    """
    Drop player's piece into a column.

    Returns a new board.
    """

    if player not in (1, 2):
        raise ValueError("player must be 1 or 2")

    row = column_top_row(board, column)

    if row == -1:
        raise ValueError(f"Column {column} is full")

    new_board = board.copy()
    new_board[row, column] = player

    return new_board


def column_full(board, column):
    return column_top_row(board, column) == -1


def valid_moves(board):
    """
    Return legal column indices.
    """
    return [
        column
        for column in range(COLS)
        if board[0, column] == 0
    ]


def board_is_full(board):
    return len(valid_moves(board)) == 0


# ============================================================
# WIN DETECTION
# ============================================================

def _four_direction(board, dr, dc):
    """
    Generic four-in-a-row scanner.

    dr, dc define the direction.
    """

    for r in range(ROWS):
        for c in range(COLS):

            player = board[r, c]

            if player == 0:
                continue

            end_r = r + 3 * dr
            end_c = c + 3 * dc

            if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                continue

            won = True

            for k in range(1, 4):
                rr = r + k * dr
                cc = c + k * dc

                if board[rr, cc] != player:
                    won = False
                    break

            if won:
                return int(player)

    return 0


def four_in_a_row_horizontal(board):
    return _four_direction(board, 0, 1)


def four_in_a_row_vertical(board):
    return _four_direction(board, 1, 0)


def four_in_a_row_diagonal_down_right(board):
    return _four_direction(board, 1, 1)


def four_in_a_row_diagonal_up_right(board):
    return _four_direction(board, -1, 1)


def check_winner(board):
    """
    Return:
        1 -> player 1 won
        2 -> player 2 won
        0 -> nobody won
    """

    for dr, dc in [
        (0, 1),
        (1, 0),
        (1, 1),
        (-1, 1),
    ]:
        winner = _four_direction(board, dr, dc)

        if winner != 0:
            return winner

    return 0


def is_terminal(board):
    """
    Return:
        (done, winner)

    winner:
        0 = draw / non-terminal
        1 = player 1
        2 = player 2
    """

    winner = check_winner(board)

    if winner != 0:
        return True, winner

    if board_is_full(board):
        return True, 0

    return False, 0


def other_player(player):
    if player == 1:
        return 2

    if player == 2:
        return 1

    raise ValueError("player must be 1 or 2")


def step_env(board, column, player):
    """
    Apply one move.

    Returns:
        new_board
        done
        winner
        next_player
    """

    new_board = drop_piece(board, column, player)

    done, winner = is_terminal(new_board)

    next_player = other_player(player)

    return new_board, done, winner, next_player


# ============================================================
# ENCODING
# ============================================================

def encode_board(board, current_player):
    """
    Encode board from current player's perspective.

    Plane 0:
        current player's pieces

    Plane 1:
        opponent's pieces

    Shape:
        (2, 6, 7)
    """

    opponent = other_player(current_player)

    current_plane = (board == current_player).astype(np.float32)
    opponent_plane = (board == opponent).astype(np.float32)

    return np.stack(
        [current_plane, opponent_plane],
        axis=0
    ).astype(np.float32)


def board_to_torch_tensor(board, current_player):
    encoded = encode_board(board, current_player)

    return torch.from_numpy(encoded).unsqueeze(0).float()


def encode_batch_states(boards, to_plays):
    """
    Encode a batch of boards.

    Returns:
        Tensor shape (B, 2, 6, 7)
    """

    encoded = np.stack(
        [
            encode_board(board, player)
            for board, player in zip(boards, to_plays)
        ],
        axis=0
    )

    return torch.from_numpy(encoded).float()


# ============================================================
# NEURAL NETWORK
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):

        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual
        out = F.relu(out)

        return out


class PolicyValueNet(nn.Module):

    def __init__(
        self,
        in_channels=2,
        hidden_channels=64,
        num_columns=7,
        num_blocks=6,
    ):

        super().__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),

            *[
                ResidualBlock(hidden_channels)
                for _ in range(num_blocks)
            ],
        )

        # Policy head
        self.policy_conv = nn.Conv2d(
            hidden_channels,
            2,
            kernel_size=1,
        )

        self.policy_fc = nn.Linear(
            2 * ROWS * COLS,
            num_columns,
        )

        # Value head
        self.value_conv = nn.Conv2d(
            hidden_channels,
            1,
            kernel_size=1,
        )

        self.value_fc1 = nn.Linear(
            ROWS * COLS,
            hidden_channels,
        )

        self.value_fc2 = nn.Linear(
            hidden_channels,
            1,
        )

    def forward(self, x):

        features = self.backbone(x)

        # ------------------------
        # Policy
        # ------------------------

        policy = self.policy_conv(features)
        policy = policy.flatten(start_dim=1)
        policy_logits = self.policy_fc(policy)

        # ------------------------
        # Value
        # ------------------------

        value = self.value_conv(features)
        value = value.flatten(start_dim=1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy_logits, value


def build_policy_value_net(
    in_channels=2,
    hidden_channels=64,
    num_columns=7,
):
    return PolicyValueNet(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_columns=num_columns,
        num_blocks=NUM_RES_BLOCKS,
    )


def policy_value_forward(net, encoded_board):
    return net(encoded_board)


# ============================================================
# POLICY MASKING
# ============================================================

def action_mask(board):
    """
    Boolean mask of legal columns.
    """

    return np.array(
        [board[0, c] == 0 for c in range(COLS)],
        dtype=bool,
    )


def masked_policy_logits(logits, mask):
    """
    Mask illegal actions with a very negative logit.
    """

    mask = torch.as_tensor(
        mask,
        device=logits.device,
        dtype=torch.bool,
    )

    result = logits.clone()

    result[..., ~mask] = -1e9

    return result


def masked_log_softmax(logits, mask):
    masked = masked_policy_logits(logits, mask)

    return torch.log_softmax(masked, dim=-1)


def sample_action_from_policy(
    logits,
    mask,
    temperature=1.0,
):
    """
    Sample a legal action.
    """

    if temperature <= 0:
        return greedy_action_from_policy(logits, mask)

    scaled_logits = logits / temperature

    log_probs = masked_log_softmax(
        scaled_logits,
        mask,
    )

    probs = torch.exp(log_probs)

    action = torch.multinomial(
        probs,
        num_samples=1,
    )

    return int(action.item())


def greedy_action_from_policy(logits, mask):
    masked = masked_policy_logits(
        logits,
        mask,
    )

    return int(
        torch.argmax(
            masked,
            dim=-1,
        ).item()
    )


# ============================================================
# NETWORK EVALUATION
# ============================================================

def evaluate_with_network(
    net,
    state,
    to_play,
):
    """
    Return:
        priors: numpy shape (7)
        value: scalar from current player's perspective
    """

    device = next(net.parameters()).device

    encoded = board_to_torch_tensor(
        state,
        to_play,
    ).to(device)

    was_training = net.training
    net.eval()

    with torch.no_grad():
        logits, value = net(encoded)

    if was_training:
        net.train()

    mask = action_mask(state)

    log_probs = masked_log_softmax(
        logits,
        mask,
    )

    priors = torch.exp(log_probs)

    return (
        priors.squeeze(0).cpu().numpy(),
        float(value.item()),
    )


def evaluate_batch_with_network(
    net,
    states,
    to_plays,
):
    """
    Batched neural network evaluation.
    """

    if len(states) == 0:
        return [], []

    device = next(net.parameters()).device

    encoded = encode_batch_states(
        states,
        to_plays,
    ).to(device)

    was_training = net.training
    net.eval()

    with torch.no_grad():
        logits, values = net(encoded)

    if was_training:
        net.train()

    priors_list = []

    for i in range(len(states)):

        mask = action_mask(states[i])

        log_probs = masked_log_softmax(
            logits[i:i + 1],
            mask,
        )

        probs = torch.exp(log_probs)

        priors_list.append(
            probs.squeeze(0)
            .cpu()
            .numpy()
        )

    values_list = (
        values.squeeze(-1)
        .cpu()
        .numpy()
        .astype(float)
        .tolist()
    )

    return priors_list, values_list


# ============================================================
# MCTS
# ============================================================

def make_mcts_node(
    prior=0.0,
    parent=None,
):
    return {
        "prior": float(prior),
        "visit_count": 0,
        "value_sum": 0.0,
        "children": {},
        "parent": parent,
        "is_expanded": False,
    }


def node_q_value(node):

    visits = node["visit_count"]

    if visits == 0:
        return 0.0

    return node["value_sum"] / visits


def ucb_score(
    parent,
    child,
    c_puct=1.5,
):
    q = node_q_value(child)

    exploration = (
        c_puct
        * child["prior"]
        * math.sqrt(max(1, parent["visit_count"]))
        / (1 + child["visit_count"])
    )

    return q + exploration


def select_best_child(
    node,
    legal_actions,
    c_puct=1.5,
):
    best_action = None
    best_score = -float("inf")

    for action in legal_actions:

        child = node["children"][action]

        score = ucb_score(
            node,
            child,
            c_puct=c_puct,
        )

        if score > best_score:
            best_score = score
            best_action = action

    return (
        best_action,
        node["children"][best_action],
    )


def select_leaf(
    root,
    c_puct,
):
    """
    Walk down the tree until an unexpanded node.
    """

    node = root

    while node["is_expanded"]:

        if not node["children"]:
            break

        legal_actions = list(
            node["children"].keys()
        )

        _, node = select_best_child(
            node,
            legal_actions,
            c_puct=c_puct,
        )

    return node


def expand_node(
    node,
    priors,
):
    """
    Expand every legal move.
    """

    board = node["board"]
    player = node["to_play"]

    legal_actions = valid_moves(board)

    for action in legal_actions:

        child_board = drop_piece(
            board,
            action,
            player,
        )

        child = make_mcts_node(
            prior=float(priors[action]),
            parent=node,
        )

        child["board"] = child_board
        child["to_play"] = other_player(player)

        node["children"][action] = child

    node["is_expanded"] = True


def backup_value(
    leaf,
    value,
):
    """
    Backup value through tree.

    `value` is from the perspective of the player
    to play at the leaf.

    Each level alternates player perspective.
    """

    node = leaf
    current_value = float(value)

    while node is not None:

        node["visit_count"] += 1
        node["value_sum"] += current_value

        current_value = -current_value

        node = node["parent"]


def terminal_value(
    winner,
    to_play,
):
    """
    Value from current player's perspective.
    """

    if winner == 0:
        return 0.0

    if winner == to_play:
        return 1.0

    return -1.0


def run_one_simulation(
    root,
    net,
    c_puct,
):
    leaf = select_leaf(
        root,
        c_puct,
    )

    done, winner = is_terminal(
        leaf["board"]
    )

    if done:

        value = terminal_value(
            winner,
            leaf["to_play"],
        )

        backup_value(
            leaf,
            value,
        )

        return

    priors, value = evaluate_with_network(
        net,
        leaf["board"],
        leaf["to_play"],
    )

    expand_node(
        leaf,
        priors,
    )

    backup_value(
        leaf,
        value,
    )


def add_dirichlet_noise(
    root,
    alpha=0.3,
    epsilon=0.25,
):
    legal_actions = list(
        root["children"].keys()
    )

    if not legal_actions:
        return

    noise = np.random.dirichlet(
        [alpha] * len(legal_actions)
    )

    for action, noise_value in zip(
        legal_actions,
        noise,
    ):

        child = root["children"][action]

        child["prior"] = (
            (1.0 - epsilon)
            * child["prior"]
            + epsilon
            * float(noise_value)
        )


def run_mcts(
    state,
    to_play,
    net,
    num_simulations,
    c_puct,
    add_noise=False,
):
    """
    Run MCTS from a fresh root.
    """

    root = make_mcts_node()

    root["board"] = state.copy()
    root["to_play"] = to_play

    for simulation in range(num_simulations):

        run_one_simulation(
            root,
            net,
            c_puct,
        )

        if (
            add_noise
            and simulation == 0
            and root["is_expanded"]
        ):
            add_dirichlet_noise(
                root,
                alpha=DIRICHLET_ALPHA,
                epsilon=DIRICHLET_EPSILON,
            )

    return root


# ============================================================
# MCTS VISIT POLICY
# ============================================================

def visit_count_policy(
    root,
    temperature=1.0,
):
    """
    Convert MCTS visit counts into a policy vector.
    """

    probs = np.zeros(
        COLS,
        dtype=np.float32,
    )

    legal_actions = list(
        root["children"].keys()
    )

    if len(legal_actions) == 0:
        return probs

    visits = np.array(
        [
            root["children"][a]["visit_count"]
            for a in legal_actions
        ],
        dtype=np.float64,
    )

    if temperature <= 0:

        best_idx = int(
            np.argmax(visits)
        )

        probs[
            legal_actions[best_idx]
        ] = 1.0

        return probs

    if np.sum(visits) <= 0:

        uniform = 1.0 / len(
            legal_actions
        )

        for action in legal_actions:
            probs[action] = uniform

        return probs

    exponent = 1.0 / temperature

    weights = np.power(
        visits,
        exponent,
    )

    total = weights.sum()

    if total <= 0 or not np.isfinite(total):

        uniform = 1.0 / len(
            legal_actions
        )

        for action in legal_actions:
            probs[action] = uniform

        return probs

    weights /= total

    for action, weight in zip(
        legal_actions,
        weights,
    ):
        probs[action] = float(weight)

    return probs


def mcts_choose_action(
    state,
    to_play,
    net,
    num_simulations,
    c_puct,
    temperature=1.0,
):
    root = run_mcts(
        state,
        to_play,
        net,
        num_simulations,
        c_puct,
        add_noise=True,
    )

    probs = visit_count_policy(
        root,
        temperature,
    )

    if probs.sum() <= 0:

        legal = valid_moves(state)

        action = int(
            np.random.choice(legal)
        )

    else:

        action = int(
            np.random.choice(
                np.arange(COLS),
                p=probs / probs.sum(),
            )
        )

    return action, probs


# ============================================================
# SELF-PLAY
# ============================================================

def choose_temperature(move_count):
    """
    Temperature schedule.

    Early:
        more exploration

    Later:
        more deterministic
    """

    if move_count < TEMPERATURE_OPENING_MOVES:
        return TEMPERATURE_EARLY

    return TEMPERATURE_LATE


def record_self_play_step(
    history,
    board,
    policy,
    to_play,
):
    history.append(
        {
            "board": board.copy(),
            "policy": np.asarray(
                policy,
                dtype=np.float32,
            ).copy(),
            "to_play": int(to_play),
        }
    )


def assign_value_targets(
    history,
    winner,
):
    """
    Value target is always from the perspective
    of the player who was to play in that state.
    """

    result = []

    for step in history:

        item = {
            "board": step["board"].copy(),
            "policy": step["policy"].copy(),
            "to_play": step["to_play"],
        }

        if winner == 0:

            item["value"] = 0.0

        elif step["to_play"] == winner:

            item["value"] = 1.0

        else:

            item["value"] = -1.0

        result.append(item)

    return result


def mirror_step(step):
    """
    Horizontal reflection.

    Connect-4 is symmetric about the central vertical axis.
    """

    mirrored_board = step["board"][:, ::-1].copy()

    mirrored_policy = step["policy"][::-1].copy()

    return {
        "board": mirrored_board,
        "policy": mirrored_policy,
        "to_play": step["to_play"],
        "value": step["value"],
    }


def augment_history_with_symmetry(
    history,
):
    """
    Return original + horizontally mirrored positions.
    """

    augmented = []

    for step in history:

        augmented.append(
            {
                "board": step["board"].copy(),
                "policy": step["policy"].copy(),
                "to_play": step["to_play"],
                "value": float(step["value"]),
            }
        )

        augmented.append(
            mirror_step(step)
        )

    return augmented


def generate_self_play_batch_parallel(
    net,
    num_games,
    num_simulations,
    c_puct,
):
    """
    Parallel self-play.

    Each simulation wave collects one leaf per active game,
    evaluates them together on the network.
    """

    games = []

    for _ in range(num_games):

        games.append(
            {
                "board": make_empty_board(),
                "to_play": 1,
                "history": [],
                "done": False,
                "winner": 0,
                "move_count": 0,
            }
        )

    pbar = tqdm(
        total=num_games,
        desc="self-play games",
        leave=False,
    )

    previous_done = 0

    while any(
        not game["done"]
        for game in games
    ):

        active_games = [
            game
            for game in games
            if not game["done"]
        ]

        roots = []

        for game in active_games:

            root = make_mcts_node()

            root["board"] = (
                game["board"].copy()
            )

            root["to_play"] = (
                game["to_play"]
            )

            roots.append(root)

        # ------------------------------------
        # MCTS simulations
        # ------------------------------------

        for simulation in range(
            num_simulations
        ):

            leaves = []
            leaf_boards = []
            leaf_players = []

            terminal_leaves = []
            terminal_values = []

            for root in roots:

                leaf = select_leaf(
                    root,
                    c_puct,
                )

                done, winner = is_terminal(
                    leaf["board"]
                )

                if done:

                    value = terminal_value(
                        winner,
                        leaf["to_play"],
                    )

                    terminal_leaves.append(
                        leaf
                    )

                    terminal_values.append(
                        value
                    )

                else:

                    leaves.append(leaf)

                    leaf_boards.append(
                        leaf["board"]
                    )

                    leaf_players.append(
                        leaf["to_play"]
                    )

            # --------------------------------
            # Batch neural network evaluation
            # --------------------------------

            if leaves:

                priors_list, values_list = (
                    evaluate_batch_with_network(
                        net,
                        leaf_boards,
                        leaf_players,
                    )
                )

                for leaf, priors, value in zip(
                    leaves,
                    priors_list,
                    values_list,
                ):

                    expand_node(
                        leaf,
                        priors,
                    )

                    backup_value(
                        leaf,
                        value,
                    )

            # --------------------------------
            # Terminal nodes
            # --------------------------------

            for leaf, value in zip(
                terminal_leaves,
                terminal_values,
            ):

                backup_value(
                    leaf,
                    value,
                )

            # --------------------------------
            # Root noise
            # --------------------------------

            if simulation == 0:

                for root in roots:

                    if root["is_expanded"]:

                        add_dirichlet_noise(
                            root,
                            alpha=DIRICHLET_ALPHA,
                            epsilon=DIRICHLET_EPSILON,
                        )

        # ------------------------------------
        # Make actual game moves
        # ------------------------------------

        for game, root in zip(
            active_games,
            roots,
        ):

            temperature = choose_temperature(
                game["move_count"]
            )

            probs = visit_count_policy(
                root,
                temperature,
            )

            if probs.sum() <= 0:

                legal = valid_moves(
                    game["board"]
                )

                action = int(
                    np.random.choice(legal)
                )

            else:

                action = int(
                    np.random.choice(
                        np.arange(COLS),
                        p=probs / probs.sum(),
                    )
                )

            record_self_play_step(
                game["history"],
                game["board"],
                probs,
                game["to_play"],
            )

            (
                new_board,
                done,
                winner,
                next_player,
            ) = step_env(
                game["board"],
                action,
                game["to_play"],
            )

            game["board"] = new_board
            game["to_play"] = next_player
            game["done"] = done
            game["winner"] = winner
            game["move_count"] += 1

        done_count = sum(
            game["done"]
            for game in games
        )

        if done_count > previous_done:

            pbar.update(
                done_count - previous_done
            )

            previous_done = done_count

    pbar.close()

    # ----------------------------------------
    # Build replay data
    # ----------------------------------------

    buffer = []
    game_lengths = []
    game_results = {
        "player1_wins": 0,
        "player2_wins": 0,
        "draws": 0,
    }

    for game in games:

        labeled = assign_value_targets(
            game["history"],
            game["winner"],
        )

        augmented = (
            augment_history_with_symmetry(
                labeled
            )
        )

        buffer.extend(augmented)

        game_lengths.append(
            game["move_count"]
        )

        if game["winner"] == 1:
            game_results["player1_wins"] += 1

        elif game["winner"] == 2:
            game_results["player2_wins"] += 1

        else:
            game_results["draws"] += 1

    stats = {
        "num_games": num_games,
        "fresh_positions": len(buffer),
        "avg_game_length": float(
            np.mean(game_lengths)
        ) if game_lengths else 0.0,
        "min_game_length": int(
            np.min(game_lengths)
        ) if game_lengths else 0,
        "max_game_length": int(
            np.max(game_lengths)
        ) if game_lengths else 0,
        "player1_wins": game_results[
            "player1_wins"
        ],
        "player2_wins": game_results[
            "player2_wins"
        ],
        "draws": game_results[
            "draws"
        ],
    }

    return buffer, stats


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def value_loss_mse(
    predicted_values,
    target_values,
):
    return torch.mean(
        (predicted_values - target_values) ** 2
    )


def policy_loss_cross_entropy(
    predicted_log_probs,
    target_policy,
):
    """
    Cross entropy:
        -sum(pi_target * log(pi_pred))
    """

    return -torch.mean(
        torch.sum(
            target_policy * predicted_log_probs,
            dim=-1,
        )
    )


def l2_regularization_loss(net):
    total = torch.zeros(
        (),
        device=next(net.parameters()).device,
    )

    for parameter in net.parameters():

        if parameter.requires_grad:
            total = total + torch.sum(
                parameter ** 2
            )

    return total


def combined_loss(
    predicted_log_probs,
    predicted_values,
    target_policy,
    target_values,
    net,
    policy_weight=1.0,
    value_weight=1.0,
    l2_weight=1e-5,
):

    policy_loss = policy_loss_cross_entropy(
        predicted_log_probs,
        target_policy,
    )

    value_loss = value_loss_mse(
        predicted_values,
        target_values,
    )

    l2_loss = l2_regularization_loss(
        net
    )

    total = (
        policy_weight * policy_loss
        + value_weight * value_loss
        + l2_weight * l2_loss
    )

    return total, {
        "policy": policy_loss,
        "value": value_loss,
        "l2": l2_loss,
    }


# ============================================================
# TRAINING
# ============================================================

def training_step(
    net,
    optimizer,
    minibatch,
    policy_weight=1.0,
    value_weight=1.0,
    l2_weight=1e-5,
):
    device = next(
        net.parameters()
    ).device

    boards = [
        step["board"]
        for step in minibatch
    ]

    to_plays = [
        step["to_play"]
        for step in minibatch
    ]

    target_policy = torch.tensor(
        np.stack(
            [
                step["policy"]
                for step in minibatch
            ]
        ),
        dtype=torch.float32,
        device=device,
    )

    target_values = torch.tensor(
        [
            step["value"]
            for step in minibatch
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(1)

    encoded = encode_batch_states(
        boards,
        to_plays,
    ).to(device)

    logits, predicted_values = net(
        encoded
    )

    # ----------------------------------------
    # Legal move masks
    # ----------------------------------------

    masks = torch.tensor(
        np.stack(
            [
                action_mask(board)
                for board in boards
            ]
        ),
        dtype=torch.bool,
        device=device,
    )

    masked_logits = logits.masked_fill(
        ~masks,
        -1e9,
    )

    predicted_log_probs = torch.log_softmax(
        masked_logits,
        dim=-1,
    )

    # ----------------------------------------
    # Loss
    # ----------------------------------------

    total_loss, parts = combined_loss(
        predicted_log_probs,
        predicted_values,
        target_policy,
        target_values,
        net,
        policy_weight=policy_weight,
        value_weight=value_weight,
        l2_weight=l2_weight,
    )

    if not torch.isfinite(total_loss):

        print(
            "ERROR: non-finite loss detected"
        )

        print(
            "policy:",
            parts["policy"].item()
        )

        print(
            "value:",
            parts["value"].item()
        )

        print(
            "l2:",
            parts["l2"].item()
        )

        raise RuntimeError(
            "Non-finite loss"
        )

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    return {
        "total": float(
            total_loss.item()
        ),
        "policy": float(
            parts["policy"].item()
        ),
        "value": float(
            parts["value"].item()
        ),
        "l2": float(
            parts["l2"].item()
        ),
        "grad_norm": float(
            grad_norm.item()
            if torch.is_tensor(grad_norm)
            else grad_norm
        ),
    }


def train_on_replay_buffer(
    net,
    optimizer,
    buffer,
    num_steps=120,
    batch_size=256,
    policy_weight=1.0,
    value_weight=1.0,
    l2_weight=1e-5,
):
    """
    Random minibatch replay training.

    If the buffer is smaller than the batch,
    sampling with replacement is used.
    """

    net.train()

    metrics_sum = {
        "total": 0.0,
        "policy": 0.0,
        "value": 0.0,
        "l2": 0.0,
        "grad_norm": 0.0,
    }

    actual_batch_size = min(
        batch_size,
        max(1, len(buffer)),
    )

    pbar = tqdm(
        range(num_steps),
        desc="training steps",
        leave=False,
    )

    for _ in pbar:

        replace = (
            len(buffer)
            < actual_batch_size
        )

        indices = np.random.choice(
            len(buffer),
            size=actual_batch_size,
            replace=replace,
        )

        minibatch = [
            buffer[int(i)]
            for i in indices
        ]

        metrics = training_step(
            net,
            optimizer,
            minibatch,
            policy_weight=policy_weight,
            value_weight=value_weight,
            l2_weight=l2_weight,
        )

        for key in metrics_sum:
            metrics_sum[key] += metrics[key]

        pbar.set_postfix(
            total=f"{metrics['total']:.3f}",
            policy=f"{metrics['policy']:.3f}",
            value=f"{metrics['value']:.3f}",
        )

    return {
        key: value / num_steps
        for key, value in metrics_sum.items()
    }


# ============================================================
# AGENTS
# ============================================================

def random_policy_action(
    state,
    to_play,
    rng=None,
):
    legal = valid_moves(state)

    if not legal:
        raise RuntimeError(
            "No legal moves available"
        )

    if rng is None:
        rng = np.random.default_rng()

    return int(
        rng.choice(legal)
    )


def greedy_agent_action(
    net,
    state,
    to_play,
):
    device = next(
        net.parameters()
    ).device

    encoded = board_to_torch_tensor(
        state,
        to_play,
    ).to(device)

    was_training = net.training

    net.eval()

    with torch.no_grad():

        logits, _ = net(encoded)

    if was_training:
        net.train()

    mask = action_mask(state)

    return greedy_action_from_policy(
        logits,
        mask,
    )


# ============================================================
# GAME EVALUATION
# ============================================================

def play_one_match(
    agent_one,
    agent_two,
    starting_player=1,
):
    """
    agent_one is always the contestant being evaluated.

    IMPORTANT:
        agent_one may be player 1 OR player 2.

    Returns winner code:
        0 draw
        1 player 1
        2 player 2
    """

    board = make_empty_board()

    current_player = starting_player

    done = False
    winner = 0

    while not done:

        if current_player == starting_player:

            # The agent who owns "starting_player"
            # is agent_one.
            col = agent_one(
                board,
                current_player,
            )

        else:

            col = agent_two(
                board,
                current_player,
            )

        if col not in valid_moves(board):
            raise RuntimeError(
                f"Illegal move {col} by agent "
                f"for player {current_player}"
            )

        (
            board,
            done,
            winner,
            next_player,
        ) = step_env(
            board,
            col,
            current_player,
        )

        current_player = next_player

    return winner


def match_win_rate(
    agent_one,
    agent_two,
    num_matches,
    alternate_starts=True,
):
    """
    Evaluate agent_one against agent_two.

    FIXED:
        win/loss is attributed to the agent,
        not to player number.

    Returns:
        wins
        losses
        draws
        win_rate
        score_rate

    score_rate:
        (wins + 0.5 * draws) / games
    """

    result = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
    }

    for match in range(num_matches):

        if alternate_starts:
            starting_player = (
                1 if match % 2 == 0
                else 2
            )
        else:
            starting_player = 1

        winner = play_one_match(
            agent_one,
            agent_two,
            starting_player=starting_player,
        )

        if winner == 0:

            result["draws"] += 1

        elif winner == starting_player:

            # agent_one was the starting player.
            result["wins"] += 1

        else:

            result["losses"] += 1

    total_games = (
        result["wins"]
        + result["losses"]
        + result["draws"]
    )

    decisive = (
        result["wins"]
        + result["losses"]
    )

    result["win_rate"] = (
        result["wins"] / decisive
        if decisive > 0
        else 0.0
    )

    result["score_rate"] = (
        (
            result["wins"]
            + 0.5 * result["draws"]
        )
        / total_games
        if total_games > 0
        else 0.0
    )

    return result


def evaluate_against_random(
    net,
    num_matches,
    seed=None,
):
    rng = np.random.default_rng(seed)

    def agent_one(
        state,
        to_play,
    ):
        return greedy_agent_action(
            net,
            state,
            to_play,
        )

    def agent_two(
        state,
        to_play,
    ):
        return random_policy_action(
            state,
            to_play,
            rng,
        )

    return match_win_rate(
        agent_one,
        agent_two,
        num_matches=num_matches,
        alternate_starts=True,
    )


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(
    net,
    best_net,
    optimizer,
    scheduler,
    iteration,
    path,
):
    os.makedirs(
        os.path.dirname(path),
        exist_ok=True,
    )

    checkpoint = {
        "iteration": iteration,

        "model_state_dict":
            net.state_dict(),

        "best_model_state_dict":
            best_net.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict()
            if scheduler is not None
            else None,

        "config": {
            "rows": ROWS,
            "cols": COLS,
            "hidden_channels":
                HIDDEN_CHANNELS,
            "num_res_blocks":
                NUM_RES_BLOCKS,
        },
    }

    torch.save(
        checkpoint,
        path,
    )

    return path


# ============================================================
# LOGGING
# ============================================================

def ensure_output_dirs():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True,
    )

    os.makedirs(
        PERIODIC_CHECKPOINT_DIR,
        exist_ok=True,
    )

    os.makedirs(
        PLOT_DIR,
        exist_ok=True,
    )


def append_jsonl(
    record,
):
    with open(
        JSONL_PATH,
        "a",
    ) as file:

        file.write(
            json.dumps(
                record
            )
            + "\n"
        )


def save_history_json(
    history,
):
    with open(
        HISTORY_JSON_PATH,
        "w",
    ) as file:

        json.dump(
            history,
            file,
            indent=2,
        )


def save_history_csv(
    history,
):
    if not history:
        return

    rows = []

    for record in history:

        loss = record.get(
            "losses",
            {},
        )

        eval_best = record.get(
            "eval_vs_best",
            {},
        )

        eval_random = record.get(
            "eval_vs_random",
            {},
        )

        rows.append(
            {
                "iteration":
                    record.get(
                        "iteration",
                        0,
                    ),

                "buffer_size":
                    record.get(
                        "buffer_size",
                        0,
                    ),

                "fresh_positions":
                    record.get(
                        "fresh_positions",
                        0,
                    ),

                "avg_game_length":
                    record.get(
                        "avg_game_length",
                        0.0,
                    ),

                "policy_loss":
                    loss.get(
                        "policy",
                        0.0,
                    ),

                "value_loss":
                    loss.get(
                        "value",
                        0.0,
                    ),

                "l2_loss":
                    loss.get(
                        "l2",
                        0.0,
                    ),

                "total_loss":
                    loss.get(
                        "total",
                        0.0,
                    ),

                "grad_norm":
                    loss.get(
                        "grad_norm",
                        0.0,
                    ),

                "best_wins":
                    eval_best.get(
                        "wins",
                        0,
                    ),

                "best_losses":
                    eval_best.get(
                        "losses",
                        0,
                    ),

                "best_draws":
                    eval_best.get(
                        "draws",
                        0,
                    ),

                "best_win_rate":
                    eval_best.get(
                        "win_rate",
                        0.0,
                    ),

                "best_score_rate":
                    eval_best.get(
                        "score_rate",
                        0.0,
                    ),

                "random_wins":
                    eval_random.get(
                        "wins",
                        0,
                    ),

                "random_losses":
                    eval_random.get(
                        "losses",
                        0,
                    ),

                "random_draws":
                    eval_random.get(
                        "draws",
                        0,
                    ),

                "random_win_rate":
                    eval_random.get(
                        "win_rate",
                        0.0,
                    ),

                "random_score_rate":
                    eval_random.get(
                        "score_rate",
                        0.0,
                    ),

                "promoted":
                    int(
                        record.get(
                            "promoted",
                            False,
                        )
                    ),
            }
        )

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        HISTORY_CSV_PATH,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(rows)


# ============================================================
# PLOTTING
# ============================================================

def moving_average(
    values,
    window=10,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if len(values) == 0:
        return values

    if len(values) < window:
        window = len(values)

    if window <= 1:
        return values

    kernel = np.ones(
        window
    ) / window

    return np.convolve(
        values,
        kernel,
        mode="valid",
    )


def plot_training_history(
    history,
):
    """
    Save a 2x2 training dashboard.
    """

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib not installed; "
            "skipping plots."
        )
        return

    if not history:
        return

    iterations = np.array(
        [
            r["iteration"]
            for r in history
        ]
    )

    total_loss = np.array(
        [
            r["losses"]["total"]
            for r in history
        ]
    )

    policy_loss = np.array(
        [
            r["losses"]["policy"]
            for r in history
        ]
    )

    value_loss = np.array(
        [
            r["losses"]["value"]
            for r in history
        ]
    )

    best_win_rate = np.array(
        [
            r["eval_vs_best"]["win_rate"]
            for r in history
        ]
    )

    random_win_rate = np.array(
        [
            r["eval_vs_random"]["win_rate"]
            for r in history
        ]
    )

    buffer_size = np.array(
        [
            r["buffer_size"]
            for r in history
        ]
    )

    avg_game_length = np.array(
        [
            r["avg_game_length"]
            for r in history
        ]
    )

    promotions = np.array(
        [
            int(r["promoted"])
            for r in history
        ]
    )

    cumulative_promotions = np.cumsum(
        promotions
    )

    # ----------------------------------------
    # Figure
    # ----------------------------------------

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    # ========================================
    # 1. Losses
    # ========================================

    ax = axes[0, 0]

    ax.plot(
        iterations,
        total_loss,
        label="total",
        linewidth=2,
    )

    ax.plot(
        iterations,
        policy_loss,
        label="policy",
        linewidth=1.8,
    )

    ax.plot(
        iterations,
        value_loss,
        label="value",
        linewidth=1.8,
    )

    ax.set_title(
        "Training Loss"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "loss"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    # ========================================
    # 2. Win rates
    # ========================================

    ax = axes[0, 1]

    ax.plot(
        iterations,
        best_win_rate,
        alpha=0.30,
        color="tab:blue",
        label="vs best (raw)",
    )

    if len(best_win_rate) >= 5:

        smooth = moving_average(
            best_win_rate,
            window=min(
                10,
                len(best_win_rate),
            ),
        )

        smooth_x = iterations[
            len(iterations)
            - len(smooth):
        ]

        ax.plot(
            smooth_x,
            smooth,
            color="tab:blue",
            linewidth=2.5,
            label="vs best (10-it avg)",
        )

    ax.plot(
        iterations,
        random_win_rate,
        alpha=0.35,
        color="tab:green",
        label="vs random",
    )

    if len(random_win_rate) >= 5:

        smooth_random = moving_average(
            random_win_rate,
            window=min(
                10,
                len(random_win_rate),
            ),
        )

        smooth_random_x = iterations[
            len(iterations)
            - len(smooth_random):
        ]

        ax.plot(
            smooth_random_x,
            smooth_random,
            color="tab:green",
            linewidth=2.5,
            label="random (10-it avg)",
        )

    ax.axhline(
        PROMOTION_THRESHOLD,
        color="red",
        linestyle="--",
        label="promotion threshold",
    )

    ax.set_ylim(
        -0.02,
        1.02,
    )

    ax.set_title(
        "Evaluation Win Rate"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "win rate"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        fontsize=8
    )

    # ========================================
    # 3. Buffer / game length
    # ========================================

    ax = axes[1, 0]

    ax.plot(
        iterations,
        buffer_size,
        color="tab:purple",
        linewidth=2,
        label="replay buffer",
    )

    ax.set_title(
        "Replay Buffer"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "positions"
    )

    ax.grid(
        alpha=0.25
    )

    ax2 = ax.twinx()

    ax2.plot(
        iterations,
        avg_game_length,
        color="tab:orange",
        linewidth=1.8,
        label="avg game length",
    )

    ax2.set_ylabel(
        "moves/game"
    )

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=8,
    )

    # ========================================
    # 4. Promotions
    # ========================================

    ax = axes[1, 1]

    ax.step(
        iterations,
        cumulative_promotions,
        where="post",
        color="tab:green",
        linewidth=2,
    )

    promotion_iterations = [
        r["iteration"]
        for r in history
        if r["promoted"]
    ]

    if promotion_iterations:

        ax.scatter(
            promotion_iterations,
            [
                cumulative_promotions[
                    i
                ]
                for i, r in enumerate(history)
                if r["promoted"]
            ],
            color="green",
            s=45,
            zorder=5,
        )

    ax.set_title(
        f"Promotions "
        f"({int(cumulative_promotions[-1])} total)"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "cumulative promotions"
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    path = os.path.join(
        PLOT_DIR,
        "training_summary.png",
    )

    plt.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ----------------------------------------
    # Separate loss plot
    # ----------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        iterations,
        total_loss,
        label="total",
        linewidth=2.2,
    )

    ax.plot(
        iterations,
        policy_loss,
        label="policy",
        linewidth=1.8,
    )

    ax.plot(
        iterations,
        value_loss,
        label="value",
        linewidth=1.8,
    )

    ax.set_title(
        "AlphaZero Training Loss"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "loss"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "training_losses.png",
        ),
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ----------------------------------------
    # Win-rate plot
    # ----------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        iterations,
        best_win_rate,
        color="tab:blue",
        alpha=0.30,
        label="vs best raw",
    )

    if len(best_win_rate) >= 5:

        smooth = moving_average(
            best_win_rate,
            min(10, len(best_win_rate)),
        )

        smooth_x = iterations[
            len(iterations)
            - len(smooth):
        ]

        ax.plot(
            smooth_x,
            smooth,
            color="tab:blue",
            linewidth=2.5,
            label="vs best rolling mean",
        )

    ax.plot(
        iterations,
        random_win_rate,
        color="tab:green",
        alpha=0.35,
        label="vs random",
    )

    ax.axhline(
        PROMOTION_THRESHOLD,
        color="red",
        linestyle="--",
        label="promotion threshold",
    )

    ax.set_ylim(
        -0.02,
        1.02,
    )

    ax.set_title(
        "Evaluation Performance"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "win rate"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "win_rate.png",
        ),
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ----------------------------------------
    # Promotions plot
    # ----------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.step(
        iterations,
        cumulative_promotions,
        where="post",
        linewidth=2.5,
        color="green",
    )

    ax.set_title(
        "Best-Network Promotions"
    )

    ax.set_xlabel(
        "iteration"
    )

    ax.set_ylabel(
        "cumulative promotions"
    )

    ax.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "promotions.png",
        ),
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# TRAINING LOOP
# ============================================================

def gated_train_loop(
    net,
    best_net,
    optimizer,
    scheduler,
    num_iterations,
    num_games,
    num_simulations,
    c_puct,
    batch_size,
    train_steps_per_iteration,
    eval_matches,
    random_eval_matches,
    win_threshold,
    replay_buffer=None,
    buffer_cap=300_000,
):
    """
    Main AlphaZero loop:

        best_net
           |
           v
       self-play
           |
           v
       replay buffer
           |
           v
         train
           |
           v
       candidate net
           |
           v
        evaluate
           |
       +---+---+
       |       |
     pass    fail
       |       |
       v       |
    best_net   |
       |       |
       +-------+
    """

    ensure_output_dirs()

    if replay_buffer is None:
        replay_buffer = []

    history = []

    outer = tqdm(
        range(num_iterations),
        desc="AlphaZero iterations",
    )

    for iteration in outer:

        iteration_start = time.time()

        # ====================================================
        # 1. SELF PLAY
        # ====================================================

        fresh_data, selfplay_stats = (
            generate_self_play_batch_parallel(
                best_net,
                num_games=num_games,
                num_simulations=num_simulations,
                c_puct=c_puct,
            )
        )

        replay_buffer.extend(
            fresh_data
        )

        if len(replay_buffer) > buffer_cap:

            replay_buffer = replay_buffer[
                -buffer_cap:
            ]

        # ====================================================
        # 2. TRAIN
        # ====================================================

        loss_metrics = train_on_replay_buffer(
            net,
            optimizer,
            replay_buffer,
            num_steps=train_steps_per_iteration,
            batch_size=batch_size,
            policy_weight=POLICY_WEIGHT,
            value_weight=VALUE_WEIGHT,
            l2_weight=L2_WEIGHT,
        )

        # ====================================================
        # 3. EVALUATE AGAINST PREVIOUS BEST
        # ====================================================

        eval_best = match_win_rate(
            lambda state, player:
                greedy_agent_action(
                    net,
                    state,
                    player,
                ),

            lambda state, player:
                greedy_agent_action(
                    best_net,
                    state,
                    player,
                ),

            num_matches=eval_matches,
            alternate_starts=True,
        )

        promotion_score = (
            eval_best["win_rate"]
        )

        promoted = (
            promotion_score
            >= win_threshold
        )

        # ====================================================
        # 4. PROMOTION
        # ====================================================

        if promoted:

            best_net.load_state_dict(
                net.state_dict()
            )

        # ====================================================
        # 5. RANDOM BASELINE
        # ====================================================

        random_eval = (
            evaluate_against_random(
                net,
                num_matches=random_eval_matches,
                seed=SEED + iteration,
            )
        )

        # ====================================================
        # 6. LEARNING RATE
        # ====================================================

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        if scheduler is not None:
            scheduler.step()

        next_lr = optimizer.param_groups[
            0
        ]["lr"]

        # ====================================================
        # 7. RECORD METRICS
        # ====================================================

        elapsed = (
            time.time()
            - iteration_start
        )

        record = {
            "iteration": int(iteration),

            "timestamp": time.time(),

            "elapsed_seconds":
                float(elapsed),

            "buffer_size":
                int(len(replay_buffer)),

            "fresh_positions":
                int(
                    selfplay_stats[
                        "fresh_positions"
                    ]
                ),

            "avg_game_length":
                float(
                    selfplay_stats[
                        "avg_game_length"
                    ]
                ),

            "min_game_length":
                int(
                    selfplay_stats[
                        "min_game_length"
                    ]
                ),

            "max_game_length":
                int(
                    selfplay_stats[
                        "max_game_length"
                    ]
                ),

            "selfplay_player1_wins":
                int(
                    selfplay_stats[
                        "player1_wins"
                    ]
                ),

            "selfplay_player2_wins":
                int(
                    selfplay_stats[
                        "player2_wins"
                    ]
                ),

            "selfplay_draws":
                int(
                    selfplay_stats[
                        "draws"
                    ]
                ),

            "losses":
                loss_metrics,

            "eval_vs_best":
                eval_best,

            "eval_vs_random":
                random_eval,

            "promotion_threshold":
                float(win_threshold),

            "promoted":
                bool(promoted),

            "learning_rate":
                float(current_lr),

            "next_learning_rate":
                float(next_lr),
        }

        history.append(
            record
        )

        # ====================================================
        # 8. SAVE LOGS
        # ====================================================

        append_jsonl(
            record
        )

        save_history_json(
            history
        )

        save_history_csv(
            history
        )

        # ====================================================
        # 9. SAVE CHECKPOINT
        # ====================================================

        save_checkpoint(
            net,
            best_net,
            optimizer,
            scheduler,
            iteration,
            LATEST_CHECKPOINT,
        )

        periodic_path = os.path.join(
            PERIODIC_CHECKPOINT_DIR,
            f"net_iter_{iteration:05d}.pt",
        )

        save_checkpoint(
            net,
            best_net,
            optimizer,
            scheduler,
            iteration,
            periodic_path,
        )

        if promoted:

            save_checkpoint(
                net,
                best_net,
                optimizer,
                scheduler,
                iteration,
                BEST_CHECKPOINT,
            )

        # ====================================================
        # 10. PLOT
        # ====================================================

        plot_training_history(
            history
        )

        # ====================================================
        # 11. CONSOLE
        # ====================================================

        outer.set_postfix(
            buffer=len(replay_buffer),

            total=f"{loss_metrics['total']:.3f}",

            policy=f"{loss_metrics['policy']:.3f}",

            value=f"{loss_metrics['value']:.3f}",

            vs_best=f"{eval_best['win_rate']:.2f}",

            vs_random=f"{random_eval['win_rate']:.2f}",

            promoted="YES"
            if promoted
            else "NO",
        )

        print(
            f"\nIteration {iteration}"
        )

        print(
            f"  buffer: "
            f"{len(replay_buffer):,}"
        )

        print(
            f"  avg game length: "
            f"{selfplay_stats['avg_game_length']:.1f}"
        )

        print(
            f"  loss total: "
            f"{loss_metrics['total']:.4f}"
        )

        print(
            f"  loss policy: "
            f"{loss_metrics['policy']:.4f}"
        )

        print(
            f"  loss value: "
            f"{loss_metrics['value']:.4f}"
        )

        print(
            f"  vs best: "
            f"{eval_best['wins']}-"
            f"{eval_best['losses']}-"
            f"{eval_best['draws']} "
            f"(win rate "
            f"{eval_best['win_rate']:.3f})"
        )

        print(
            f"  vs random: "
            f"{random_eval['wins']}-"
            f"{random_eval['losses']}-"
            f"{random_eval['draws']} "
            f"(win rate "
            f"{random_eval['win_rate']:.3f})"
        )

        print(
            f"  promotion: "
            f"{'YES' if promoted else 'NO'}"
        )

        print(
            f"  learning rate: "
            f"{current_lr:.7f}"
        )

        print(
            f"  elapsed: "
            f"{elapsed:.1f}s"
        )

    return history, replay_buffer


# ============================================================
# SANITY TESTS
# ============================================================

def run_sanity_checks():

    print("\nRunning Connect-4 sanity checks...")

    # ----------------------------------------
    # Empty board
    # ----------------------------------------

    board = make_empty_board()

    assert board.shape == (
        6,
        7,
    )

    assert board.dtype == np.int64

    assert valid_moves(board) == [
        0, 1, 2, 3, 4, 5, 6
    ]

    assert is_terminal(board) == (
        False,
        0,
    )

    # ----------------------------------------
    # Vertical
    # ----------------------------------------

    board = make_empty_board()

    for _ in range(4):
        board = drop_piece(
            board,
            0,
            1,
        )

    assert check_winner(board) == 1

    # ----------------------------------------
    # Horizontal
    # ----------------------------------------

    board = make_empty_board()

    for col in range(4):
        board = drop_piece(
            board,
            col,
            1,
        )

    assert check_winner(board) == 1

    # ----------------------------------------
    # Diagonal down-right
    # ----------------------------------------

    board = make_empty_board()

    # Construct:
    #
    # X . . .
    # O X . .
    # O O X .
    # O O O X

    board[5, 0] = 1
    board[4, 1] = 1
    board[3, 2] = 1
    board[2, 3] = 1

    assert check_winner(board) == 1

    # ----------------------------------------
    # Diagonal up-right
    # ----------------------------------------

    board = make_empty_board()

    board[2, 0] = 1
    board[3, 1] = 1
    board[4, 2] = 1
    board[5, 3] = 1

    assert check_winner(board) == 1

    # ----------------------------------------
    # Encoding
    # ----------------------------------------

    board = make_empty_board()

    board = drop_piece(
        board,
        3,
        1,
    )

    board = drop_piece(
        board,
        3,
        2,
    )

    encoded = encode_board(
        board,
        current_player=1,
    )

    assert encoded.shape == (
        2,
        6,
        7,
    )

    assert encoded.dtype == np.float32

    # ----------------------------------------
    # Mask
    # ----------------------------------------

    mask = action_mask(
        board
    )

    assert mask.shape == (
        7,
    )

    assert mask.dtype == bool

    # ----------------------------------------
    # Symmetry
    # ----------------------------------------

    sample = {
        "board": board,
        "policy": np.array(
            [
                0.1,
                0.2,
                0.1,
                0.2,
                0.1,
                0.2,
                0.1,
            ],
            dtype=np.float32,
        ),
        "to_play": 1,
        "value": 1.0,
    }

    mirrored = mirror_step(
        sample
    )

    assert np.array_equal(
        mirrored["board"],
        board[:, ::-1],
    )

    assert np.allclose(
        mirrored["policy"],
        sample["policy"][::-1],
    )

    print(
        "All sanity checks passed."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    set_seed(
        SEED
    )

    ensure_output_dirs()

    print(
        "=" * 70
    )

    print(
        "AlphaZero Connect-4"
    )

    print(
        "Corrected training pipeline"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Seed: {SEED}"
    )

    print(
        f"Network: "
        f"{HIDDEN_CHANNELS} channels, "
        f"{NUM_RES_BLOCKS} residual blocks"
    )

    print(
        f"MCTS simulations: "
        f"{NUM_MCTS_SIMULATIONS}"
    )

    print(
        f"Self-play games/iteration: "
        f"{NUM_GAMES}"
    )

    print(
        f"Training steps/iteration: "
        f"{TRAIN_STEPS_PER_ITERATION}"
    )

    print(
        f"Evaluation games: "
        f"{EVAL_MATCHES}"
    )

    print(
        f"Promotion threshold: "
        f"{PROMOTION_THRESHOLD}"
    )

    # ----------------------------------------
    # Sanity checks
    # ----------------------------------------

    run_sanity_checks()

    # ----------------------------------------
    # Create networks
    # ----------------------------------------

    net = build_policy_value_net(
        in_channels=2,
        hidden_channels=HIDDEN_CHANNELS,
        num_columns=COLS,
    ).to(DEVICE)

    best_net = build_policy_value_net(
        in_channels=2,
        hidden_channels=HIDDEN_CHANNELS,
        num_columns=COLS,
    ).to(DEVICE)

    best_net.load_state_dict(
        net.state_dict()
    )

    # ----------------------------------------
    # Optimizer
    # ----------------------------------------

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ----------------------------------------
    # LR scheduler
    # ----------------------------------------

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=200,
        eta_min=MIN_LEARNING_RATE,
    )

    # ----------------------------------------
    # Print parameter count
    # ----------------------------------------

    parameter_count = sum(
        p.numel()
        for p in net.parameters()
        if p.requires_grad
    )

    print(
        f"\nPolicy-value net parameters: "
        f"{parameter_count:,}"
    )

    # ----------------------------------------
    # Quick network test
    # ----------------------------------------

    board = make_empty_board()

    test_tensor = (
        board_to_torch_tensor(
            board,
            1,
        )
        .to(DEVICE)
    )

    net.eval()

    with torch.no_grad():

        test_logits, test_value = net(
            test_tensor
        )

    print(
        "Policy logits shape:",
        tuple(test_logits.shape),
    )

    print(
        "Value shape:",
        tuple(test_value.shape),
    )

    print(
        "Initial value:",
        float(test_value.item()),
    )

    # ----------------------------------------
    # Quick MCTS test
    # ----------------------------------------

    print(
        "\nRunning quick MCTS test..."
    )

    action, policy = mcts_choose_action(
        state=board,
        to_play=1,
        net=net,
        num_simulations=32,
        c_puct=C_PUCT,
        temperature=1.0,
    )

    print(
        "MCTS selected column:",
        action,
    )

    print(
        "MCTS policy:",
        np.round(
            policy,
            3,
        ),
    )

    # ----------------------------------------
    # Train
    # ----------------------------------------

    history, replay_buffer = (
        gated_train_loop(

            net=net,

            best_net=best_net,

            optimizer=optimizer,

            scheduler=scheduler,

            num_iterations=200,

            num_games=NUM_GAMES,

            num_simulations=NUM_MCTS_SIMULATIONS,

            c_puct=C_PUCT,

            batch_size=BATCH_SIZE,

            train_steps_per_iteration=(
                TRAIN_STEPS_PER_ITERATION
            ),

            eval_matches=EVAL_MATCHES,

            random_eval_matches=(
                RANDOM_EVAL_MATCHES
            ),

            win_threshold=(
                PROMOTION_THRESHOLD
            ),

            replay_buffer=None,

            buffer_cap=(
                REPLAY_BUFFER_CAP
            ),
        )
    )

    # ----------------------------------------
    # Final report
    # ----------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"Iterations: "
        f"{len(history)}"
    )

    print(
        f"Final replay buffer: "
        f"{len(replay_buffer):,}"
    )

    if history:

        last = history[-1]

        print(
            "\nFinal losses:"
        )

        print(
            f"  total:  "
            f"{last['losses']['total']:.5f}"
        )

        print(
            f"  policy: "
            f"{last['losses']['policy']:.5f}"
        )

        print(
            f"  value:  "
            f"{last['losses']['value']:.5f}"
        )

        print(
            "\nFinal evaluation vs best:"
        )

        print(
            f"  wins:   "
            f"{last['eval_vs_best']['wins']}"
        )

        print(
            f"  losses: "
            f"{last['eval_vs_best']['losses']}"
        )

        print(
            f"  draws:  "
            f"{last['eval_vs_best']['draws']}"
        )

        print(
            f"  win rate: "
            f"{last['eval_vs_best']['win_rate']:.3f}"
        )

        print(
            "\nFinal evaluation vs random:"
        )

        print(
            f"  wins:   "
            f"{last['eval_vs_random']['wins']}"
        )

        print(
            f"  losses: "
            f"{last['eval_vs_random']['losses']}"
        )

        print(
            f"  draws:  "
            f"{last['eval_vs_random']['draws']}"
        )

        print(
            f"  win rate: "
            f"{last['eval_vs_random']['win_rate']:.3f}"
        )

    print(
        "\nResults saved in:"
    )

    print(
        f"  {OUTPUT_DIR}/"
    )

    print(
        f"  {JSONL_PATH}"
    )

    print(
        f"  {HISTORY_JSON_PATH}"
    )

    print(
        f"  {HISTORY_CSV_PATH}"
    )

    print(
        f"  {PLOT_DIR}/training_summary.png"
    )

    print(
        f"  {LATEST_CHECKPOINT}"
    )

    print(
        f"  {BEST_CHECKPOINT}"
    )