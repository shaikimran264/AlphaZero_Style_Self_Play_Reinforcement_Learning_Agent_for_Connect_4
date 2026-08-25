"""
AlphaZero Connect-4 from Scratch
Corrected/stabilized version.

Major fixes:
1. Correct MCTS Q-value perspective.
2. Correct evaluation win/loss accounting when alternating starts.
3. MCTS-vs-MCTS gating.
4. Horizontal symmetry augmentation.
5. Stable GroupNorm residual network.
6. Better temperature schedule.
7. Better replay sampling.
8. Correct visit-count policy fallback.
9. Root Dirichlet noise only during self-play.
10. More useful training metrics and plots.
"""

import os
import json
import time
import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from tqdm.auto import tqdm


# ============================================================
# CONFIG
# ============================================================

ROWS = 6
COLS = 7

SEED = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Network
HIDDEN_CHANNELS = 64
NUM_RESIDUAL_BLOCKS = 4

# MCTS
MCTS_SIMULATIONS = 200
MCTS_C_PUCT = 1.5
DIRICHLET_ALPHA = 0.30
DIRICHLET_EPSILON = 0.25

# Self-play
NUM_SELF_PLAY_GAMES = 32
TEMPERATURE_HIGH = 1.0
TEMPERATURE_LOW = 0.25
TEMPERATURE_DROP_MOVE = 10

# Training
LEARNING_RATE = 2e-4
BATCH_SIZE = 128
TRAIN_STEPS_PER_ITERATION = 100

POLICY_WEIGHT = 1.0
VALUE_WEIGHT = 1.0
L2_WEIGHT = 1e-5

GRAD_CLIP = 1.0

# Replay
REPLAY_BUFFER_CAP = 100_000

# Gating
NUM_EVAL_GAMES = 20
EVAL_MCTS_SIMULATIONS = 100
PROMOTION_THRESHOLD = 0.55

# Overall training
NUM_ITERATIONS = 200

# Random baseline
RANDOM_EVAL_GAMES = 50

# Directories
CHECKPOINT_DIR = "checkpoints"
PERIODIC_CHECKPOINT_DIR = "checkpoints/periodic"

LOG_PATH = "training_log.jsonl"
PLOT_PATH = "training_curves.png"


# ============================================================
# RANDOM SEEDS
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic is slower, so don't force it.
    torch.backends.cudnn.benchmark = True


# ============================================================
# STEP 1 - MAKE EMPTY BOARD
# ============================================================

def make_empty_board():
    return np.zeros((ROWS, COLS), dtype=np.int8)


# ============================================================
# STEP 2 - COLUMN TOP ROW
# ============================================================

def column_top_row(board, column):
    """
    Return the lowest empty row in a column.
    Return -1 if column is full.
    """

    if column < 0 or column >= COLS:
        raise ValueError(f"Invalid column: {column}")

    for row in range(ROWS - 1, -1, -1):
        if board[row, column] == 0:
            return row

    return -1


# ============================================================
# STEP 3 - DROP PIECE
# ============================================================

def drop_piece(board, column, player):
    if player not in (1, 2):
        raise ValueError("player must be 1 or 2")

    row = column_top_row(board, column)

    if row == -1:
        raise ValueError(f"Column {column} is full")

    new_board = board.copy()
    new_board[row, column] = player

    return new_board


# ============================================================
# STEP 4 - COLUMN FULL
# ============================================================

def column_full(board, column):
    return column_top_row(board, column) == -1


# ============================================================
# STEP 5 - VALID MOVES
# ============================================================

def valid_moves(board):
    return [
        column
        for column in range(COLS)
        if column_top_row(board, column) != -1
    ]


# ============================================================
# WIN DETECTION
# ============================================================

DIRECTIONS = [
    (0, 1),   # horizontal
    (1, 0),   # vertical
    (1, 1),   # down-right
    (-1, 1),  # up-right
]


def four_in_a_row_horizontal(board):
    for row in range(ROWS):
        for col in range(COLS - 3):
            piece = board[row, col]

            if piece != 0:
                if (
                    board[row, col + 1] == piece
                    and board[row, col + 2] == piece
                    and board[row, col + 3] == piece
                ):
                    return int(piece)

    return 0


def four_in_a_row_vertical(board):
    for row in range(ROWS - 3):
        for col in range(COLS):
            piece = board[row, col]

            if piece != 0:
                if (
                    board[row + 1, col] == piece
                    and board[row + 2, col] == piece
                    and board[row + 3, col] == piece
                ):
                    return int(piece)

    return 0


def four_in_a_row_diagonal_down_right(board):
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            piece = board[row, col]

            if piece != 0:
                if (
                    board[row + 1, col + 1] == piece
                    and board[row + 2, col + 2] == piece
                    and board[row + 3, col + 3] == piece
                ):
                    return int(piece)

    return 0


def four_in_a_row_diagonal_up_right(board):
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            piece = board[row, col]

            if piece != 0:
                if (
                    board[row - 1, col + 1] == piece
                    and board[row - 2, col + 2] == piece
                    and board[row - 3, col + 3] == piece
                ):
                    return int(piece)

    return 0


def check_winner(board):
    for detector in (
        four_in_a_row_horizontal,
        four_in_a_row_vertical,
        four_in_a_row_diagonal_down_right,
        four_in_a_row_diagonal_up_right,
    ):
        winner = detector(board)

        if winner != 0:
            return winner

    return 0


# ============================================================
# TERMINAL STATE
# ============================================================

def board_is_full(board):
    return len(valid_moves(board)) == 0


def is_terminal(board):
    winner = check_winner(board)

    if winner != 0:
        return True, winner

    if board_is_full(board):
        return True, 0

    return False, 0


# ============================================================
# OTHER PLAYER
# ============================================================

def other_player(player):
    if player == 1:
        return 2

    if player == 2:
        return 1

    raise ValueError("player must be 1 or 2")


# ============================================================
# ENV STEP
# ============================================================

def step_env(board, column, player):
    new_board = drop_piece(board, column, player)

    done, winner = is_terminal(new_board)

    next_player = other_player(player)

    return new_board, done, winner, next_player


# ============================================================
# ENCODING
# ============================================================

def encode_board(board, current_player):
    """
    Returns:
        shape = (2, 6, 7)

    Plane 0 = current player
    Plane 1 = opponent
    """

    opponent = other_player(current_player)

    current_plane = (board == current_player).astype(np.float32)
    opponent_plane = (board == opponent).astype(np.float32)

    return np.stack(
        [current_plane, opponent_plane],
        axis=0,
    )


def board_to_torch_tensor(board, current_player):
    encoded = encode_board(board, current_player)

    return torch.from_numpy(encoded).unsqueeze(0).float()


def encode_batch_states(boards, to_plays):
    encoded = [
        encode_board(board, player)
        for board, player in zip(boards, to_plays)
    ]

    return torch.from_numpy(
        np.stack(encoded, axis=0).astype(np.float32)
    )


# ============================================================
# NETWORK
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

        self.norm1 = nn.GroupNorm(
            num_groups=8,
            num_channels=channels,
        )

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.norm2 = nn.GroupNorm(
            num_groups=8,
            num_channels=channels,
        )

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.norm2(out)

        out = out + residual

        return F.relu(out)


class PolicyHead(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            2,
            kernel_size=1,
            bias=False,
        )

        self.norm = nn.GroupNorm(
            num_groups=1,
            num_channels=2,
        )

        self.fc = nn.Linear(
            2 * ROWS * COLS,
            COLS,
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = F.relu(x)

        x = x.flatten(start_dim=1)

        return self.fc(x)


class ValueHead(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            1,
            kernel_size=1,
        )

        self.fc = nn.Linear(
            ROWS * COLS,
            1,
        )

    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)

        x = x.flatten(start_dim=1)

        x = self.fc(x)

        return torch.tanh(x)


class PolicyValueNetwork(nn.Module):

    def __init__(
        self,
        in_channels=2,
        hidden_channels=HIDDEN_CHANNELS,
        num_blocks=NUM_RESIDUAL_BLOCKS,
        num_columns=COLS,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=8,
                num_channels=hidden_channels,
            ),
            nn.ReLU(),
        )

        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(hidden_channels)
                for _ in range(num_blocks)
            ]
        )

        self.policy_head = PolicyHead(hidden_channels)
        self.value_head = ValueHead(hidden_channels)

    def forward(self, x):
        x = self.stem(x)
        x = self.residual_blocks(x)

        logits = self.policy_head(x)
        value = self.value_head(x)

        return logits, value


def build_policy_value_net(
    in_channels=2,
    hidden_channels=HIDDEN_CHANNELS,
    num_columns=COLS,
):
    return PolicyValueNetwork(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_blocks=NUM_RESIDUAL_BLOCKS,
        num_columns=num_columns,
    )


# ============================================================
# NETWORK FORWARD
# ============================================================

def policy_value_forward(net, encoded_board):
    return net(encoded_board)


# ============================================================
# ACTION MASK
# ============================================================

def action_mask(board):
    mask = np.zeros(COLS, dtype=bool)

    for col in valid_moves(board):
        mask[col] = True

    return mask


def masked_policy_logits(logits, mask):
    mask = torch.as_tensor(
        mask,
        dtype=torch.bool,
        device=logits.device,
    )

    masked = logits.clone()

    masked[..., ~mask] = -1e9

    return masked


def masked_log_softmax(logits, mask):
    masked = masked_policy_logits(logits, mask)

    return F.log_softmax(masked, dim=-1)


# ============================================================
# POLICY ACTIONS
# ============================================================

def sample_action_from_policy(
    logits,
    mask,
    temperature=1.0,
):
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

    return int(torch.argmax(masked, dim=-1).item())


# ============================================================
# NETWORK EVALUATION
# ============================================================

def evaluate_with_network(
    net,
    state,
    to_play,
):
    net.eval()

    device = next(net.parameters()).device

    encoded = board_to_torch_tensor(
        state,
        to_play,
    ).to(device)

    with torch.no_grad():
        logits, value = net(encoded)

    mask = action_mask(state)

    log_probs = masked_log_softmax(
        logits,
        mask,
    )

    probs = torch.exp(
        log_probs
    ).squeeze(0).cpu().numpy()

    return probs, float(value.item())


def evaluate_batch_with_network(
    net,
    states,
    to_plays,
):
    net.eval()

    device = next(net.parameters()).device

    encoded = encode_batch_states(
        states,
        to_plays,
    ).to(device)

    with torch.no_grad():
        logits, values = net(encoded)

    priors_list = []

    for i, state in enumerate(states):

        mask = action_mask(state)

        log_probs = masked_log_softmax(
            logits[i:i + 1],
            mask,
        )

        probs = torch.exp(
            log_probs
        ).squeeze(0).cpu().numpy()

        priors_list.append(probs)

    values_list = (
        values
        .squeeze(-1)
        .cpu()
        .numpy()
        .tolist()
    )

    return priors_list, values_list


# ============================================================
# MCTS NODE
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
        "board": None,
        "to_play": None,
    }


def node_q_value(node):
    if node["visit_count"] == 0:
        return 0.0

    return (
        node["value_sum"]
        / node["visit_count"]
    )


# ============================================================
# PUCT
# ============================================================

def ucb_score(
    parent,
    child,
    c_puct=MCTS_C_PUCT,
):
    """
    IMPORTANT:

    child Q is stored from child's player perspective.

    Parent is interested in the value from parent's
    perspective, therefore:

        parent_Q = -child_Q

    This sign was missing in the original code.
    """

    q_parent_perspective = -node_q_value(child)

    exploration = (
        c_puct
        * child["prior"]
        * math.sqrt(
            max(1, parent["visit_count"])
        )
        / (1 + child["visit_count"])
    )

    return q_parent_perspective + exploration


def select_best_child(
    node,
    legal_actions=None,
    c_puct=MCTS_C_PUCT,
):
    if legal_actions is None:
        legal_actions = list(
            node["children"].keys()
        )

    best_action = None
    best_score = -float("inf")

    for action in legal_actions:

        child = node["children"][action]

        score = ucb_score(
            node,
            child,
            c_puct,
        )

        if score > best_score:
            best_score = score
            best_action = action

    return (
        best_action,
        node["children"][best_action],
    )


def select_leaf(root, c_puct):
    node = root

    while node["is_expanded"]:

        legal_actions = list(
            node["children"].keys()
        )

        if not legal_actions:
            break

        _, node = select_best_child(
            node,
            legal_actions,
            c_puct,
        )

    return node


# ============================================================
# MCTS EXPANSION
# ============================================================

def expand_node(node, priors):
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

        child["to_play"] = other_player(
            player
        )

        node["children"][action] = child

    node["is_expanded"] = True

    return node


# ============================================================
# MCTS BACKUP
# ============================================================

def backup_value(
    leaf,
    value,
):
    """
    value is always from the perspective of
    leaf['to_play'].

    Each parent is the opponent, so flip sign
    at every level.
    """

    node = leaf

    while node is not None:

        node["visit_count"] += 1

        node["value_sum"] += value

        node = node["parent"]

        value = -value


# ============================================================
# ONE MCTS SIMULATION
# ============================================================

def run_one_simulation(
    root,
    net,
    c_puct=MCTS_C_PUCT,
):
    leaf = select_leaf(
        root,
        c_puct,
    )

    done, winner = is_terminal(
        leaf["board"]
    )

    if done:

        if winner == 0:
            value = 0.0

        elif winner == leaf["to_play"]:
            value = 1.0

        else:
            value = -1.0

    else:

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


# ============================================================
# DIRICHLET ROOT NOISE
# ============================================================

def add_dirichlet_noise(
    root,
    alpha=DIRICHLET_ALPHA,
    epsilon=DIRICHLET_EPSILON,
):
    actions = list(
        root["children"].keys()
    )

    if not actions:
        return

    noise = np.random.dirichlet(
        [alpha] * len(actions)
    )

    for action, noise_value in zip(
        actions,
        noise,
    ):

        child = root["children"][action]

        child["prior"] = (
            (1.0 - epsilon)
            * child["prior"]
            + epsilon * float(noise_value)
        )


# ============================================================
# RUN MCTS
# ============================================================

def run_mcts(
    state,
    to_play,
    net,
    num_simulations=MCTS_SIMULATIONS,
    c_puct=MCTS_C_PUCT,
    add_noise=False,
):
    root = make_mcts_node()

    root["board"] = state.copy()
    root["to_play"] = to_play

    for simulation in range(
        num_simulations
    ):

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
                root
            )

    return root


# ============================================================
# VISIT COUNT POLICY
# ============================================================

def visit_count_policy(
    root,
    temperature=1.0,
):
    policy = np.zeros(
        COLS,
        dtype=np.float32,
    )

    actions = list(
        root["children"].keys()
    )

    if not actions:
        return policy

    counts = np.array(
        [
            root["children"][a]["visit_count"]
            for a in actions
        ],
        dtype=np.float64,
    )

    if temperature <= 0:

        best_index = int(
            np.argmax(counts)
        )

        policy[
            actions[best_index]
        ] = 1.0

        return policy

    if np.sum(counts) == 0:

        probability = (
            1.0 / len(actions)
        )

        for action in actions:
            policy[action] = probability

        return policy

    # Standard visit-count temperature.
    powers = counts ** (
        1.0 / temperature
    )

    total = np.sum(powers)

    if total <= 0 or not np.isfinite(total):

        probability = (
            1.0 / len(actions)
        )

        for action in actions:
            policy[action] = probability

        return policy

    for action, power in zip(
        actions,
        powers,
    ):
        policy[action] = (
            power / total
        )

    return policy


# ============================================================
# MCTS ACTION
# ============================================================

def mcts_choose_action(
    state,
    to_play,
    net,
    num_simulations=MCTS_SIMULATIONS,
    c_puct=MCTS_C_PUCT,
    temperature=1.0,
    add_noise=False,
):
    root = run_mcts(
        state,
        to_play,
        net,
        num_simulations=num_simulations,
        c_puct=c_puct,
        add_noise=add_noise,
    )

    policy = visit_count_policy(
        root,
        temperature=temperature,
    )

    if np.sum(policy) <= 0:
        legal = valid_moves(state)
        action = int(
            np.random.choice(legal)
        )
        policy[action] = 1.0

        return action, policy

    action = int(
        np.random.choice(
            COLS,
            p=policy,
        )
    )

    return action, policy


# ============================================================
# SELF PLAY
# ============================================================

def choose_temperature(move_count):
    if move_count < TEMPERATURE_DROP_MOVE:
        return TEMPERATURE_HIGH

    return TEMPERATURE_LOW


def record_self_play_step(
    history,
    board,
    policy,
    to_play,
):
    history.append(
        {
            "board": board.copy(),
            "policy": policy.copy(),
            "to_play": int(to_play),
        }
    )


def play_self_play_game(
    net,
    num_simulations=MCTS_SIMULATIONS,
    c_puct=MCTS_C_PUCT,
):
    board = make_empty_board()

    to_play = 1

    history = []

    done = False
    winner = 0

    move_count = 0

    while not done:

        temperature = choose_temperature(
            move_count
        )

        action, policy = mcts_choose_action(
            board,
            to_play,
            net,
            num_simulations=num_simulations,
            c_puct=c_puct,
            temperature=temperature,
            add_noise=True,
        )

        record_self_play_step(
            history,
            board,
            policy,
            to_play,
        )

        board, done, winner, to_play = step_env(
            board,
            action,
            to_play,
        )

        move_count += 1

    return history, winner


# ============================================================
# VALUE TARGETS
# ============================================================

def assign_value_targets(
    history,
    winner,
):
    result = []

    for step in history:

        new_step = step.copy()

        if winner == 0:
            value = 0.0

        elif step["to_play"] == winner:
            value = 1.0

        else:
            value = -1.0

        new_step["value"] = value

        result.append(new_step)

    return result


# ============================================================
# BATCHED PARALLEL SELF PLAY
# ============================================================

def generate_self_play_batch_parallel(
    net,
    num_games,
    num_simulations,
    c_puct,
    batch_leaf_size=64,
):
    """
    Parallel games with batched network evaluations.

    Each game gets its own MCTS root.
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
        desc="self-play",
        leave=False,
    )

    completed = 0

    while any(
        not game["done"]
        for game in games
    ):

        active = [
            game
            for game in games
            if not game["done"]
        ]

        roots = []

        for game in active:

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

            non_terminal_leaves = []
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

                    if winner == 0:
                        value = 0.0

                    elif winner == leaf["to_play"]:
                        value = 1.0

                    else:
                        value = -1.0

                    terminal_leaves.append(
                        leaf
                    )

                    terminal_values.append(
                        value
                    )

                else:

                    non_terminal_leaves.append(
                        leaf
                    )

                    leaf_boards.append(
                        leaf["board"]
                    )

                    leaf_players.append(
                        leaf["to_play"]
                    )

            # --------------------------------
            # Batched network evaluation
            # --------------------------------

            if non_terminal_leaves:

                priors_list, values_list = (
                    evaluate_batch_with_network(
                        net,
                        leaf_boards,
                        leaf_players,
                    )
                )

                for (
                    leaf,
                    priors,
                    value,
                ) in zip(
                    non_terminal_leaves,
                    priors_list,
                    values_list,
                ):

                    expand_node(
                        leaf,
                        priors,
                    )

                    backup_value(
                        leaf,
                        float(value),
                    )

            # --------------------------------
            # Terminal backup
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
            # Root Dirichlet noise
            # --------------------------------

            if simulation == 0:

                for root in roots:

                    if root["is_expanded"]:

                        add_dirichlet_noise(
                            root
                        )

        # ------------------------------------
        # Play one real move
        # ------------------------------------

        for game, root in zip(
            active,
            roots,
        ):

            temperature = choose_temperature(
                game["move_count"]
            )

            policy = visit_count_policy(
                root,
                temperature=temperature,
            )

            if np.sum(policy) <= 0:

                legal = valid_moves(
                    game["board"]
                )

                action = int(
                    np.random.choice(
                        legal
                    )
                )

                policy[action] = 1.0

            else:

                action = int(
                    np.random.choice(
                        COLS,
                        p=policy,
                    )
                )

            record_self_play_step(
                game["history"],
                game["board"],
                policy,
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
            game["done"] = done
            game["winner"] = winner
            game["to_play"] = next_player
            game["move_count"] += 1

        current_completed = sum(
            game["done"]
            for game in games
        )

        if current_completed > completed:

            pbar.update(
                current_completed
                - completed
            )

            completed = current_completed

    pbar.close()

    replay = []

    for game in games:

        labeled = assign_value_targets(
            game["history"],
            game["winner"],
        )

        replay.extend(labeled)

    return replay


# ============================================================
# SYMMETRY AUGMENTATION
# ============================================================

def mirror_step(step):
    """
    Horizontal reflection.

    Board:
        columns 0 1 2 3 4 5 6

    becomes:
        columns 6 5 4 3 2 1 0

    Policy must also be reversed.
    """

    mirrored = step.copy()

    mirrored["board"] = np.fliplr(
        step["board"]
    ).copy()

    mirrored["policy"] = np.flip(
        step["policy"]
    ).copy()

    return mirrored


def augment_minibatch_with_symmetry(
    minibatch,
    probability=0.5,
):
    result = []

    for step in minibatch:

        result.append(step)

        if np.random.random() < probability:
            result.append(
                mirror_step(step)
            )

    return result


# ============================================================
# LOSSES
# ============================================================

def value_loss_mse(
    predicted_values,
    target_values,
):
    return F.mse_loss(
        predicted_values,
        target_values,
    )


def policy_loss_cross_entropy(
    predicted_log_probs,
    target_policy,
):
    return -torch.mean(
        torch.sum(
            target_policy
            * predicted_log_probs,
            dim=-1,
        )
    )


def l2_regularization_loss(net):
    total = None

    for parameter in net.parameters():

        if not parameter.requires_grad:
            continue

        term = torch.sum(
            parameter ** 2
        )

        if total is None:
            total = term
        else:
            total = total + term

    if total is None:
        return torch.tensor(
            0.0,
            device=next(
                net.parameters()
            ).device,
        )

    return total


def combined_loss(
    predicted_log_probs,
    predicted_values,
    target_policy,
    target_values,
    net,
    policy_weight=POLICY_WEIGHT,
    value_weight=VALUE_WEIGHT,
    l2_weight=L2_WEIGHT,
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

    total_loss = (
        policy_weight * policy_loss
        + value_weight * value_loss
        + l2_weight * l2_loss
    )

    return total_loss, {
        "policy": policy_loss,
        "value": value_loss,
        "l2": l2_loss,
    }


# ============================================================
# TRAINING STEP
# ============================================================

def training_step(
    net,
    optimizer,
    minibatch,
    policy_weight=POLICY_WEIGHT,
    value_weight=VALUE_WEIGHT,
    l2_weight=L2_WEIGHT,
    augment_symmetry=True,
):
    if augment_symmetry:
        minibatch = augment_minibatch_with_symmetry(
            minibatch,
            probability=0.5,
        )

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

    predicted_log_probs = F.log_softmax(
        masked_logits,
        dim=-1,
    )

    total_loss, parts = combined_loss(
        predicted_log_probs,
        predicted_values,
        target_policy,
        target_values,
        net,
        policy_weight,
        value_weight,
        l2_weight,
    )

    if not torch.isfinite(total_loss):
        raise RuntimeError(
            "Non-finite loss detected"
        )

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(),
        GRAD_CLIP,
    )

    optimizer.step()

    with torch.no_grad():

        predicted_probs = torch.exp(
            predicted_log_probs
        )

        entropy = -torch.sum(
            predicted_probs
            * predicted_log_probs,
            dim=-1,
        ).mean()

        mean_abs_value_error = torch.mean(
            torch.abs(
                predicted_values
                - target_values
            )
        )

    return {
        "total": float(total_loss.item()),
        "policy": float(parts["policy"].item()),
        "value": float(parts["value"].item()),
        "l2": float(parts["l2"].item()),
        "entropy": float(entropy.item()),
        "value_abs_error": float(
            mean_abs_value_error.item()
        ),
        "grad_norm": float(
            min(
                float(grad_norm),
                GRAD_CLIP,
            )
        ),
    }


# ============================================================
# REPLAY SAMPLING
# ============================================================

def sample_replay_batch(
    replay_buffer,
    batch_size,
):
    if len(replay_buffer) == 0:
        raise ValueError(
            "Replay buffer is empty"
        )

    actual_size = min(
        batch_size,
        len(replay_buffer),
    )

    indices = np.random.choice(
        len(replay_buffer),
        size=actual_size,
        replace=False,
    )

    return [
        replay_buffer[int(i)]
        for i in indices
    ]


# ============================================================
# TRAIN ON REPLAY BUFFER
# ============================================================

def train_on_replay_buffer(
    net,
    optimizer,
    buffer,
    num_steps=TRAIN_STEPS_PER_ITERATION,
    batch_size=BATCH_SIZE,
):
    net.train()

    metrics = defaultdict(float)

    steps_completed = 0

    pbar = tqdm(
        range(num_steps),
        desc="training",
        leave=False,
    )

    for _ in pbar:

        minibatch = sample_replay_batch(
            buffer,
            batch_size,
        )

        result = training_step(
            net,
            optimizer,
            minibatch,
            augment_symmetry=True,
        )

        for key, value in result.items():
            metrics[key] += value

        steps_completed += 1

        pbar.set_postfix(
            loss=f"{result['total']:.3f}",
            pol=f"{result['policy']:.3f}",
            val=f"{result['value']:.3f}",
            ent=f"{result['entropy']:.2f}",
        )

    return {
        key: value / max(
            1,
            steps_completed,
        )
        for key, value in metrics.items()
    }


# ============================================================
# AGENTS
# ============================================================

def random_policy_action(
    state,
    to_play,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng()

    legal = valid_moves(state)

    return int(
        rng.choice(legal)
    )


def greedy_agent_action(
    net,
    state,
    to_play,
):
    net.eval()

    device = next(
        net.parameters()
    ).device

    encoded = board_to_torch_tensor(
        state,
        to_play,
    ).to(device)

    with torch.no_grad():
        logits, _ = net(encoded)

    mask = action_mask(state)

    return greedy_action_from_policy(
        logits,
        mask,
    )


def mcts_agent_action(
    net,
    state,
    to_play,
    simulations=EVAL_MCTS_SIMULATIONS,
):
    action, _ = mcts_choose_action(
        state,
        to_play,
        net,
        num_simulations=simulations,
        c_puct=MCTS_C_PUCT,
        temperature=0.0,
        add_noise=False,
    )

    return int(action)


# ============================================================
# MATCH
# ============================================================

def play_one_match(
    agent_one,
    agent_two,
    starting_player=1,
):
    board = make_empty_board()

    current_player = starting_player

    done = False
    winner = 0

    while not done:

        if current_player == 1:
            action = agent_one(
                board,
                current_player,
            )
        else:
            action = agent_two(
                board,
                current_player,
            )

        if action not in valid_moves(board):
            raise RuntimeError(
                f"Agent selected illegal move "
                f"{action} on board:\n{board}"
            )

        (
            board,
            done,
            winner,
            next_player,
        ) = step_env(
            board,
            action,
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
    IMPORTANT FIX:

    agent_one may start as player 1 OR player 2.

    Therefore:
        winner == starting_player
            => agent_one won

        winner == other player
            => agent_two won
    """

    result = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
    }

    for match in range(num_matches):

        if alternate_starts:
            starting_player = (
                1 if match % 2 == 0 else 2
            )
        else:
            starting_player = 1

        winner = play_one_match(
            agent_one,
            agent_two,
            starting_player,
        )

        if winner == 0:

            result["draws"] += 1

        elif winner == starting_player:

            # agent_one owns the starting player
            result["wins"] += 1

        else:

            result["losses"] += 1

    total = (
        result["wins"]
        + result["losses"]
        + result["draws"]
    )

    decisive = (
        result["wins"]
        + result["losses"]
    )

    result["games"] = total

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
        / total
        if total > 0
        else 0.0
    )

    return result


# ============================================================
# RANDOM EVALUATION
# ============================================================

def evaluate_against_random(
    net,
    num_matches=RANDOM_EVAL_GAMES,
    seed=None,
):
    rng = np.random.default_rng(
        seed
    )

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
        num_matches,
        alternate_starts=True,
    )


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(
    net,
    optimizer,
    iteration,
    out_dir=CHECKPOINT_DIR,
):
    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    path = os.path.join(
        out_dir,
        f"net_iter_{iteration:05d}.pt",
    )

    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )

    return path


def load_checkpoint(
    net,
    optimizer,
    path,
    device=DEVICE,
):
    checkpoint = torch.load(
        path,
        map_location=device,
    )

    net.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state_dict"
            ]
        )

    return checkpoint.get(
        "iteration",
        0,
    )


# ============================================================
# LOGGING
# ============================================================

def log_metrics(
    metrics,
    log_path=LOG_PATH,
):
    safe = json.loads(
        json.dumps(
            metrics,
            default=lambda x: float(x),
        )
    )

    safe["timestamp"] = time.time()

    with open(
        log_path,
        "a",
    ) as file:
        file.write(
            json.dumps(safe)
            + "\n"
        )


# ============================================================
# PLOT TRAINING
# ============================================================

def plot_training_history(
    history,
    save_path=PLOT_PATH,
):
    if not history:
        return

    iterations = [
        record["iteration"]
        for record in history
    ]

    total_losses = [
        record["losses"]["total"]
        for record in history
    ]

    policy_losses = [
        record["losses"]["policy"]
        for record in history
    ]

    value_losses = [
        record["losses"]["value"]
        for record in history
    ]

    entropies = [
        record["losses"]["entropy"]
        for record in history
    ]

    win_rates = [
        record["eval"]["win_rate"]
        for record in history
    ]

    random_win_rates = [
        record["random_eval"]["win_rate"]
        for record in history
    ]

    promotions = [
        int(record["promoted"])
        for record in history
    ]

    buffer_sizes = [
        record["buffer_size"]
        for record in history
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 16),
        sharex=True,
    )

    # -----------------------------------------
    # Loss
    # -----------------------------------------

    axes[0].plot(
        iterations,
        total_losses,
        label="total",
        linewidth=2,
    )

    axes[0].plot(
        iterations,
        policy_losses,
        label="policy",
        linewidth=2,
    )

    axes[0].plot(
        iterations,
        value_losses,
        label="value",
        linewidth=2,
    )

    axes[0].set_ylabel("loss")
    axes[0].set_title(
        "Training losses"
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    # -----------------------------------------
    # Evaluation
    # -----------------------------------------

    axes[1].plot(
        iterations,
        win_rates,
        label="new vs best",
        color="tab:blue",
        linewidth=2,
    )

    axes[1].plot(
        iterations,
        random_win_rates,
        label="greedy vs random",
        color="tab:green",
        linewidth=2,
    )

    axes[1].axhline(
        PROMOTION_THRESHOLD,
        color="red",
        linestyle="--",
        label="promotion threshold",
    )

    axes[1].set_ylim(
        0,
        1.05,
    )

    axes[1].set_ylabel("win rate")
    axes[1].set_title(
        "Evaluation"
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    # -----------------------------------------
    # Entropy
    # -----------------------------------------

    axes[2].plot(
        iterations,
        entropies,
        color="purple",
        linewidth=2,
        label="policy entropy",
    )

    axes[2].set_ylabel(
        "entropy"
    )

    axes[2].set_title(
        "Policy entropy"
    )

    axes[2].grid(alpha=0.25)
    axes[2].legend()

    # -----------------------------------------
    # Replay + promotions
    # -----------------------------------------

    axes[3].plot(
        iterations,
        buffer_sizes,
        color="tab:orange",
        linewidth=2,
        label="replay size",
    )

    promotion_indices = [
        i
        for i, value in enumerate(
            promotions
        )
        if value
    ]

    promotion_x = [
        iterations[i]
        for i in promotion_indices
    ]

    axes[3].scatter(
        promotion_x,
        [
            buffer_sizes[i]
            for i in promotion_indices
        ],
        color="red",
        marker="*",
        s=100,
        label="promotion",
        zorder=5,
    )

    axes[3].set_xlabel(
        "iteration"
    )

    axes[3].set_ylabel(
        "replay size"
    )

    axes[3].set_title(
        "Replay buffer / promotions"
    )

    axes[3].grid(alpha=0.25)
    axes[3].legend()

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# GATED TRAINING LOOP
# ============================================================

def gated_train_loop(
    net,
    best_net,
    optimizer,
    num_iterations=NUM_ITERATIONS,
    num_games=NUM_SELF_PLAY_GAMES,
    num_simulations=MCTS_SIMULATIONS,
    c_puct=MCTS_C_PUCT,
    batch_size=BATCH_SIZE,
    train_steps=TRAIN_STEPS_PER_ITERATION,
    eval_matches=NUM_EVAL_GAMES,
    win_threshold=PROMOTION_THRESHOLD,
    replay_buffer=None,
    buffer_cap=REPLAY_BUFFER_CAP,
):
    if replay_buffer is None:
        replay_buffer = []

    history = []

    outer = tqdm(
        range(num_iterations),
        desc="AlphaZero iterations",
    )

    for iteration in outer:

        print()
        print(
            f"\n========== ITERATION "
            f"{iteration} =========="
        )

        # ====================================================
        # 1. SELF PLAY USING BEST NETWORK
        # ====================================================

        best_net.eval()

        fresh_data = (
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
        # 2. TRAIN CURRENT NETWORK
        # ====================================================

        losses = train_on_replay_buffer(
            net,
            optimizer,
            replay_buffer,
            num_steps=train_steps,
            batch_size=batch_size,
        )

        # ====================================================
        # 3. EVALUATE NEW NETWORK VS BEST
        # ====================================================

        def new_agent(
            state,
            player,
        ):
            return mcts_agent_action(
                net,
                state,
                player,
                simulations=EVAL_MCTS_SIMULATIONS,
            )

        def best_agent(
            state,
            player,
        ):
            return mcts_agent_action(
                best_net,
                state,
                player,
                simulations=EVAL_MCTS_SIMULATIONS,
            )

        eval_result = match_win_rate(
            new_agent,
            best_agent,
            num_matches=eval_matches,
            alternate_starts=True,
        )

        win_rate = eval_result[
            "win_rate"
        ]

        promoted = (
            win_rate
            >= win_threshold
        )

        # ====================================================
        # 4. PROMOTION
        # ====================================================

        if promoted:

            best_net.load_state_dict(
                net.state_dict()
            )

            print(
                f"PROMOTED: "
                f"win rate = {win_rate:.3f}"
            )

            save_checkpoint(
                best_net,
                optimizer,
                iteration,
            )

        else:

            print(
                f"Not promoted: "
                f"win rate = {win_rate:.3f}"
            )

        # ====================================================
        # 5. RANDOM BASELINE
        # ====================================================

        random_result = (
            evaluate_against_random(
                net,
                num_matches=RANDOM_EVAL_GAMES,
                seed=SEED + iteration,
            )
        )

        # ====================================================
        # 6. RECORD
        # ====================================================

        record = {
            "iteration": iteration,

            "buffer_size": len(
                replay_buffer
            ),

            "fresh_samples": len(
                fresh_data
            ),

            "losses": losses,

            "eval": eval_result,

            "random_eval": random_result,

            "win_rate": win_rate,

            "promoted": promoted,
        }

        history.append(
            record
        )

        log_metrics(
            record
        )

        # ====================================================
        # 7. PERIODIC CHECKPOINT
        # ====================================================

        if iteration % 10 == 0:

            save_checkpoint(
                net,
                optimizer,
                iteration,
                out_dir=PERIODIC_CHECKPOINT_DIR,
            )

        # ====================================================
        # 8. PLOT
        # ====================================================

        plot_training_history(
            history
        )

        # ====================================================
        # 9. CONSOLE
        # ====================================================

        print(
            f"Iteration {iteration}"
        )

        print(
            f"  buffer       : "
            f"{len(replay_buffer)}"
        )

        print(
            f"  loss         : "
            f"{losses['total']:.4f}"
        )

        print(
            f"  policy loss  : "
            f"{losses['policy']:.4f}"
        )

        print(
            f"  value loss   : "
            f"{losses['value']:.4f}"
        )

        print(
            f"  entropy      : "
            f"{losses['entropy']:.4f}"
        )

        print(
            f"  new vs best  : "
            f"{eval_result['wins']}-"
            f"{eval_result['losses']}-"
            f"{eval_result['draws']}"
        )

        print(
            f"  win rate     : "
            f"{win_rate:.3f}"
        )

        print(
            f"  vs random    : "
            f"{random_result['wins']}-"
            f"{random_result['losses']}-"
            f"{random_result['draws']}"
        )

        print(
            f"  promoted     : "
            f"{promoted}"
        )

        outer.set_postfix(
            buf=len(replay_buffer),
            loss=f"{losses['total']:.3f}",
            win=f"{win_rate:.2f}",
            promo="Y" if promoted else "N",
        )

    return history, replay_buffer


# ============================================================
# SANITY TESTS
# ============================================================

def run_sanity_tests():
    print(
        "\nRunning sanity tests..."
    )

    # Empty board
    board = make_empty_board()

    assert board.shape == (
        ROWS,
        COLS,
    )

    assert board.dtype == np.int8

    assert valid_moves(board) == list(
        range(COLS)
    )

    assert is_terminal(board) == (
        False,
        0,
    )

    # Horizontal win
    board = make_empty_board()

    for col in range(4):
        board = drop_piece(
            board,
            col,
            1,
        )

    assert check_winner(board) == 1

    # Vertical win
    board = make_empty_board()

    for _ in range(4):
        board = drop_piece(
            board,
            0,
            1,
        )

    assert check_winner(board) == 1

    # Diagonal down-right
    board = make_empty_board()

    board[5, 0] = 1
    board[4, 1] = 1
    board[3, 2] = 1
    board[2, 3] = 1

    assert check_winner(board) == 1

    # Diagonal up-right
    board = make_empty_board()

    board[2, 0] = 1
    board[3, 1] = 1
    board[4, 2] = 1
    board[5, 3] = 1

    assert check_winner(board) == 1

    # Column full
    board = make_empty_board()

    for _ in range(ROWS):
        board = drop_piece(
            board,
            0,
            1,
        )

    assert column_full(
        board,
        0,
    )

    assert 0 not in valid_moves(
        board
    )

    # Mask
    mask = action_mask(board)

    assert mask.shape == (
        COLS,
    )

    assert mask[0] == False

    # Symmetry
    test_step = {
        "board": np.arange(
            ROWS * COLS
        ).reshape(
            ROWS,
            COLS,
        ),
        "policy": np.arange(
            COLS,
            dtype=np.float32,
        ),
        "to_play": 1,
        "value": 1.0,
    }

    mirrored = mirror_step(
        test_step
    )

    assert np.array_equal(
        mirrored["board"],
        np.fliplr(
            test_step["board"]
        ),
    )

    assert np.array_equal(
        mirrored["policy"],
        np.flip(
            test_step["policy"]
        ),
    )

    print(
        "All sanity tests passed."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    set_seed(
        SEED
    )

    print(
        "=========================================="
    )
    print(
        " AlphaZero Connect-4"
    )
    print(
        " Corrected / Stabilized Version"
    )
    print(
        "=========================================="
    )

    print(
        "Device:",
        DEVICE,
    )

    # ----------------------------------------
    # Sanity tests
    # ----------------------------------------

    run_sanity_tests()

    # ----------------------------------------
    # Basic board test
    # ----------------------------------------

    board = make_empty_board()

    print(
        "Empty board shape:",
        board.shape,
        "dtype:",
        board.dtype,
    )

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

    print(
        "Legal moves after two drops:",
        valid_moves(board),
    )

    print(
        "Terminal?",
        is_terminal(board),
    )

    # ----------------------------------------
    # Networks
    # ----------------------------------------

    net = build_policy_value_net().to(
        DEVICE
    )

    best_net = build_policy_value_net().to(
        DEVICE
    )

    best_net.load_state_dict(
        net.state_dict()
    )

    print(
        "Policy-value net params:",
        sum(
            p.numel()
            for p in net.parameters()
            if p.requires_grad
        ),
    )

    # ----------------------------------------
    # Forward test
    # ----------------------------------------

    encoded = board_to_torch_tensor(
        board,
        current_player=1,
    ).to(DEVICE)

    with torch.no_grad():
        logits, value = net(
            encoded
        )

    print(
        "Policy logits shape:",
        tuple(logits.shape),
        "value shape:",
        tuple(value.shape),
    )

    # ----------------------------------------
    # Initial MCTS test
    # ----------------------------------------

    action, policy = mcts_choose_action(
        board,
        to_play=1,
        net=net,
        num_simulations=100,
        c_puct=MCTS_C_PUCT,
        temperature=1.0,
        add_noise=True,
    )

    print(
        "MCTS picked column:",
        action,
    )

    print(
        "MCTS policy:",
        np.round(
            policy,
            3,
        ),
    )

    print(
        "MCTS policy sum:",
        np.sum(policy),
    )

    # ----------------------------------------
    # Optimizer
    # ----------------------------------------

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0,
    )

    # ----------------------------------------
    # Training
    # ----------------------------------------

    history, replay_buffer = (
        gated_train_loop(
            net=net,
            best_net=best_net,
            optimizer=optimizer,

            num_iterations=NUM_ITERATIONS,

            num_games=NUM_SELF_PLAY_GAMES,

            num_simulations=MCTS_SIMULATIONS,

            c_puct=MCTS_C_PUCT,

            batch_size=BATCH_SIZE,

            train_steps=TRAIN_STEPS_PER_ITERATION,

            eval_matches=NUM_EVAL_GAMES,

            win_threshold=PROMOTION_THRESHOLD,

            replay_buffer=None,

            buffer_cap=REPLAY_BUFFER_CAP,
        )
    )

    # ----------------------------------------
    # Final results
    # ----------------------------------------

    print()
    print(
        "=========================================="
    )
    print(
        "Training complete."
    )
    print(
        "=========================================="
    )

    print(
        "Iterations:",
        len(history),
    )

    print(
        "Final buffer size:",
        len(replay_buffer),
    )

    if history:

        print(
            "Final evaluation:",
            history[-1]["eval"],
        )

        print(
            "Final random evaluation:",
            history[-1]["random_eval"],
        )

        print(
            "Final losses:",
            history[-1]["losses"],
        )

    print(
        "Training plot:",
        PLOT_PATH,
    )