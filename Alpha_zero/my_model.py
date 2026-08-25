"""
AlphaZero on Connect-4 from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np
import torch.nn as nn
from tqdm.auto import tqdm

# Step 1 - make_empty_board
import numpy as np

def make_empty_board():
    """Return a 6x7 integer numpy array of zeros representing an empty Connect-4 board."""
    # TODO: create a 6x7 integer array of zeros and return it
    # pass
    array=np.zeros((6,7),dtype=int)
    return array

# Step 2 - column_top_row
def column_top_row(board, column):
    """Return the lowest empty row in `column`, or -1 if the column is full."""
    # TODO: scan the column from the bottom up and return the first empty row index
    # pass

    #In Connect Four, a column is playable only if the top cell is empty.
    if board[0][column]!=0:
        return -1
        
    for i in range(len(board)-1,-1,-1):
        if(board[i][column]==0):
            return i
    
    return -1

# Step 3 - drop_piece
def drop_piece(board, column, player):
    # TODO: place `player` in the lowest empty row of `column` and return the new board
    # pass
    landing_row=column_top_row(board,column)
    if landing_row == -1:
        raise ValueError("Column is full")
    
    new_board=board.copy()
    new_board[landing_row][column]=player

    return new_board

# Step 4 - column_full
import numpy as np

def column_full(board, column):
    """Return True if `column` has no empty rows left."""
    # TODO: check whether the column can still accept a piece
    # pass
    row=column_top_row(board,column)
    if row == -1:
        return True
    return False

# Step 5 - valid_moves
def valid_moves(board):
    # TODO: return a list of column indices that still have at least one empty row
    # pass
    valid_cols=[]
    for c in range(len(board[0])):
        row=column_top_row(board,c)
        if row !=-1:
            valid_cols.append(c)
    
    return valid_cols

# Step 6 - four_in_a_row_horizontal
def four_in_a_row_horizontal(board):
    # TODO: scan every row for four consecutive matching non-zero pieces horizontally
    # pass
    for i in range(len(board)):

        for j in range(len(board[i])-3):
            count1=0
            count2=0      
            for k in range(j,j+4):

                if board[i][k]==1:
                    count1+=1
                elif board[i][k]==2:
                    count2+=1

            if count1==4:
                return 1
            if count2==4:
                return 2
    
    return 0

# Step 7 - four_in_a_row_vertical
def four_in_a_row_vertical(board):
    # TODO: scan every column for four consecutive matching non-zero pieces vertically
    # pass
    
    for i in range(len(board[0])):

        for j in range(len(board)-3):
            count1=0
            count2=0      
            for k in range(j,j+4):

                if board[k][i]==1:
                    count1+=1
                elif board[k][i]==2:
                    count2+=1

            if count1==4:
                return 1
            if count2==4:
                return 2
    
    return 0

# Step 8 - four_in_a_row_diagonal_down_right
def four_in_a_row_diagonal_down_right(board):
    # TODO: scan every down-right diagonal of the 6x7 board for four matching non-zero pieces
    # pass
    # ro=-1
    for i in range(len(board[0])):
        # ro+=1
        row=0
        # col=i
        coli=i

        count_1=0
        count_2=0

        index_count=0

        while(row < len(board) and coli < len(board[0])):
            if board[row][coli]==1:
                count_1+=1
                count_2=0
            elif board[row][coli]==2:
                count_2+=1
                count_1=0
            else:
                count_1=0
                count_2=0
            
            # index_count+=1

            # if index_count==4:
            if count_1==4:
                    return 1
            if count_2==4:
                    return 2
                
                # index_count=0
            
            row+=1
            coli+=1
    
    # Start from left column (except top-left)
    for i in range(1,len(board)):
        row=i
        coli=0

        count_1=0
        count_2=0

        index_count=0

        while(row < len(board) and coli < len(board[0])):
            if board[row][coli]==1:
                count_1+=1
                count_2=0
            elif board[row][coli]==2:
                count_2+=1
                count_1=0
            else:
                count_1=0
                count_2=0
            
            # index_count+=1

            # if index_count==4:
            if count_1==4:
                return 1
            if count_2==4:
                return 2
                
                # index_count=0
            
            row+=1
            coli+=1


    
    return 0

# Step 9 - four_in_a_row_diagonal_up_right
def four_in_a_row_diagonal_up_right(board):
    # TODO: scan every up-right diagonal for four consecutive matching non-zero pieces
    # pass
    rows=len(board)
    cols=len(board[0])

    for i in range(rows):

        row=rows-1
        coli=i

        count_1=0
        count_2=0

        while(row >= 0 and coli < len(board[0])):
            if board[row][coli]==1:
                count_1+=1
                count_2=0
            elif board[row][coli]==2:
                count_2+=1
                count_1=0
            else:
                count_1=0
                count_2=0
            
            # index_count+=1

            # if index_count==4:
            if count_1==4:
                    return 1
            if count_2==4:
                    return 2
                
                # index_count=0
            
            row-=1
            coli+=1
    
    # Start from left column (except top-left)
    for i in range(rows-2,-1,-1):
        row=i
        coli=0

        count_1=0
        count_2=0


        while(row >= 0 and coli < len(board[0])):
            if board[row][coli]==1:
                count_1+=1
                count_2=0
            elif board[row][coli]==2:
                count_2+=1
                count_1=0
            else:
                count_1=0
                count_2=0
            
            if count_1==4:
                return 1
            if count_2==4:
                return 2
                
                # index_count=0
            
            row-=1
            coli+=1


    
    return 0

# Step 10 - check_winner
import numpy as np

def check_winner(board):
    """Return 1 or 2 if that player has four in a row, else 0."""
    # TODO: combine the four direction scans and return the first non-zero result
    # pass
    row_hor=four_in_a_row_horizontal(board)
    if row_hor !=0 :
        return row_hor

    row_ver=four_in_a_row_vertical(board)
    if row_ver !=0:
        return row_ver

    row_diag_down_right=four_in_a_row_diagonal_down_right(board)
    if row_diag_down_right !=0:
        return row_diag_down_right
    
    row_diag_up_right=four_in_a_row_diagonal_up_right(board)
    if row_diag_up_right !=0:
        return row_diag_up_right
    
    return 0

# Step 11 - board_is_full
def board_is_full(board):
    # TODO: return True when no column has an empty slot left
    # pass
    valid=valid_moves(board)

    if len(valid) ==0:
        return True
    
    return False

# Step 12 - is_terminal
def is_terminal(board):
    # TODO: return (done, winner) using check_winner and board_is_full.
    # pass

    done=False
    winner=check_winner(board)

    if winner!=0:
        return (True,winner)


    if board_is_full(board):
        done=True
        winner=check_winner(board)
        return (done,winner)
    
    return (done,winner)

# Step 13 - other_player
def other_player(player):
    # TODO: return the opponent's player code (1 <-> 2)
    # pass
    if player==1:
        return 2
    return 1

# Step 14 - step_env
def step_env(board, column, player):
    # TODO: drop piece for player, then return (new_board, done, winner, next_player).
    # pass
    new_board=drop_piece(board,column,player)
    done,winner=is_terminal(new_board)
    next_player=other_player(player)

    return (new_board,done,winner,next_player)

# Step 15 - encode_board
import torch
import numpy as np
def encode_board(board, current_player):
    """Encode a 6x7 board as a (2, 6, 7) float32 tensor from current_player's view."""
    # TODO: build two binary planes (current player, opponent) and stack them
    # pass
    opponent=other_player(current_player)
    current_board=np.zeros((6,7),dtype=int)
    opponent_board=np.zeros((6,7),dtype=int)

    for i in range(len(board)):
        for j in range(len(board[i])):
            if board[i][j]==current_player:
                current_board[i][j]=1.0
            elif board[i][j]==opponent:
                opponent_board[i][j]=1.0

    
    final_result=np.stack((current_board,opponent_board),axis=0).astype(np.float32)

    return final_result

# Step 16 - board_to_torch_tensor
import torch
def board_to_torch_tensor(board, current_player):
    # TODO: encode the board and return it as a float32 torch tensor of shape (1, 2, 6, 7).
    # pass
    encoded_board=encode_board(board,current_player)

    tensor=torch.tensor(encoded_board,dtype=torch.float32)
    tensor=tensor.unsqueeze(0)
    return tensor


# ── REPLACE Step 017 ──
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding='same')
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding='same')
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + residual)

def init_conv_backbone(in_channels=2, hidden_channels=64, num_blocks=6):
    layers = [
        nn.Conv2d(in_channels, hidden_channels, 3, padding='same'),
        nn.BatchNorm2d(hidden_channels),
        nn.ReLU(),
    ]
    for _ in range(num_blocks):
        layers.append(ResidualBlock(hidden_channels))
    return nn.Sequential(*layers)

# Step 18 - init_policy_head
import torch
import torch.nn as nn

def init_policy_head(hidden_channels=16, num_columns=7):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, num_columns) logits."""
    # TODO: build a small policy head that projects backbone features to column logits
    # pass
    conv=nn.Conv2d(in_channels=hidden_channels,out_channels=1,kernel_size=3,padding='same')
    flattened=torch.nn.Flatten()
    output=torch.nn.Linear(6*7,num_columns)

    return nn.Sequential(conv,flattened,output)

# Step 19 - init_value_head
import torch
import torch.nn as nn

def init_value_head(hidden_channels=16):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, 1) in (-1, 1)."""
    # TODO: build a value head that collapses backbone features to a single bounded scalar per board.
    # pass
    conv=nn.Conv2d(in_channels=hidden_channels,out_channels=1,kernel_size=3,padding='same')
    flattened=torch.nn.Flatten()
    output=torch.nn.Linear(6*7,1)
    act=nn.Tanh()

    return nn.Sequential(conv,flattened,output,act)

# Step 20 - build_policy_value_net
import torch
import torch.nn as nn

class network(nn.Module):
    def __init__(self,in_channels,hidden_channels,num_columns):
        super().__init__()
        self.backbone=init_conv_backbone(in_channels=in_channels,hidden_channels=hidden_channels)
        self.policy_head=init_policy_head(hidden_channels=hidden_channels,num_columns=num_columns)
        self.value_head=init_value_head(hidden_channels=hidden_channels)
    def forward(self,x):
        out_1=self.backbone(x)
        out_2=self.policy_head(out_1)
        out_3=self.value_head(out_1)

        return out_2,out_3
def build_policy_value_net(in_channels=2, hidden_channels=16, num_columns=7):
    """Compose backbone + policy head + value head into one nn.Module."""
    # TODO: build an nn.Module with backbone, policy_head, value_head attributes
    # pass

    return network(in_channels,hidden_channels,num_columns)

# Step 21 - policy_value_forward
import torch
import torch.nn as nn

def policy_value_forward(net, encoded_board):
    """Run encoded_board (B,2,6,7) through net and return (logits, value)."""
    # TODO: call the network on the encoded board and return its two outputs
    # pass
    logits,value=net(encoded_board)

    return logits,value

# Step 22 - action_mask
import numpy as np

def action_mask(board):
    # TODO: return a length-7 boolean mask, True where the column is legal
    # pass
    cols=valid_moves(board)
    valid_cols=valid_moves(board)
    out=np.zeros(7,dtype=bool)
    for i in range(7):
        if i in valid_cols:
            out[i]=1
    
    return out

# Step 23 - masked_policy_logits
import torch

def masked_policy_logits(logits, mask):
    mask = torch.as_tensor(mask, device=logits.device, dtype=torch.bool)
    new_logits = logits.clone()
    new_logits[..., ~mask] = -1e9
    return new_logits


# Step 24 - masked_log_softmax
import torch

def masked_log_softmax(logits, mask):
    new_logits = masked_policy_logits(logits, mask)
    return torch.log_softmax(new_logits, dim=-1)


# Step 25 - sample_action_from_policy
import torch

def sample_action_from_policy(logits, mask, temperature=1.0):
    """Sample a legal column from a tempered masked categorical policy."""
    # TODO: scale logits by temperature, mask illegal columns, sample one index
    # pass
    temp_logits=logits/temperature

    log_probs=masked_log_softmax(temp_logits, mask)

    probs=torch.exp(log_probs)

    col = torch.multinomial(probs,1)

    return col.item()

# Step 26 - greedy_action_from_policy
import torch

def greedy_action_from_policy(logits, mask):
    """Return the argmax legal column index from masked policy logits."""
    # TODO: mask out illegal columns then return the argmax as a python int
    # pass

    # temp_logits=logits/temperature

    log_probs=masked_log_softmax(logits, mask)

    probs=torch.exp(log_probs)

    col = torch.argmax(probs,dim=-1)

    return col.item()

# Step 27 - make_mcts_node
def make_mcts_node(prior=0.0, parent=None):
    # TODO: build a dict with prior, visit_count, value_sum, children, and parent fields.
    # pass

    mcts_node = {'prior': prior, 'visit_count': 0, 'value_sum': 0.0, 'children': {}, 'parent': parent}

    return mcts_node

# Step 28 - node_q_value
def node_q_value(node):
    # TODO: return the mean value Q = value_sum / visit_count, or 0.0 if visit_count == 0
    # pass
    if node['visit_count']==0:
        return 0.0
        
    val=node['value_sum']/node['visit_count']

    return val

# Step 29 - ucb_score
import math

def ucb_score(parent, child, c_puct=1.5):
    # TODO: return Q(child) + c_puct * prior * sqrt(N_parent) / (1 + N_child)
    # pass
    q_value=node_q_value(child)

    score=q_value + c_puct * child['prior'] * (math.sqrt(parent['visit_count']) / (1 + child['visit_count']))

    return score

# Step 30 - select_best_child
def select_best_child(node, legal_actions, c_puct=1.5):
    # TODO: return (action, child) maximizing PUCT among legal children of node.
    # pass
    
    maxi=float('-inf')
    action=None

    for act in legal_actions:
        score=ucb_score(node, node['children'][act], c_puct=c_puct)
        if score > maxi:
            maxi=score
            action=act
            
    
    return (action,node['children'][action])

# Step 31 - select_leaf
def select_leaf(root, c_puct):
    # TODO: walk down the MCTS tree picking the best PUCT child until a non-expanded node is reached
    # pass
    
    node=root
    while node.get("is_expanded", False):
        legal_actions=node['children'].keys()
        action,best_child=select_best_child(node, legal_actions, c_puct=c_puct)
        node=best_child
    
    return node

#  Step 32 - Fixed evaluate_with_network
def evaluate_with_network(net, state, to_play):
    net.eval()
    device = next(net.parameters()).device
    encoded_board = encode_board(state, to_play)
    encoded_tensor = torch.tensor(encoded_board, dtype=torch.float32, device=device).unsqueeze(0)
    
    with torch.no_grad():
        logits, val = net(encoded_tensor)
    
    mask = action_mask(state)
    log_probs = masked_log_softmax(logits, mask)
    probs = torch.exp(log_probs)
    
    return probs.squeeze(0).cpu().numpy(), val.item()


# ── ADD after Step 032 ──
def evaluate_batch_with_network(net, states, to_plays):
    """Batched version: states is a list of boards, to_plays a list of players.
    Returns (priors_list: list of (7,) np arrays, values_list: list of floats)."""
    net.eval()
    device = next(net.parameters()).device
    encoded = encode_batch_states(states, to_plays).to(device)
    with torch.no_grad():
        logits, values = net(encoded)

    priors_list = []
    for i in range(len(states)):
        mask = action_mask(states[i])
        log_probs = masked_log_softmax(logits[i:i+1], mask)
        probs = torch.exp(log_probs).squeeze(0).cpu().numpy()
        priors_list.append(probs)

    values_list = values.squeeze(-1).cpu().numpy().tolist()
    return priors_list, values_list


# Step 33 - expand_node
def expand_node(node, priors):
    # TODO: attach a child node for every legal move with the corresponding network prior
    # pass
    leaf=node
    board=node['board']
    player=node['to_play']

    valid_cols=valid_moves(board)  # valid cols or actions
    for i in range(len(valid_cols)):
        new_board = drop_piece(board, valid_cols[i], player)
        child = make_mcts_node(priors[valid_cols[i]],parent=node)
        child['board']=new_board

        child['to_play']=other_player(player)

        node['children'][valid_cols[i]]=child
    
    node['is_expanded']=True

    return node

# Step 34 - backup_value
def backup_value(leaf, value):
    # TODO: walk from leaf up through parents, updating visits and value_sum with alternating signs
    # pass
    # node=leaf
    
    while(leaf):
        parent=leaf['parent']
        leaf['value_sum'] += value
        leaf['visit_count']+=1
        leaf['visits']=leaf['visit_count']
        leaf=parent
        value = value*(-1)

# Step 35 - run_one_simulation
def run_one_simulation(root, net, c_puct):
    # TODO: run one MCTS simulation: select a leaf, evaluate, expand if non-terminal, backup.
    # pass
    if "is_expanded" not in root:
      root["is_expanded"] = False

    leaf = select_leaf(root, c_puct)

    done,winner = is_terminal(leaf['board'])

    if not done:
       priors,value = evaluate_with_network(net, leaf['board'], leaf['to_play'])
       expand_node(leaf, priors)
    else:
        if winner == 0:
            value = 0.0          # draw
        elif winner == leaf["to_play"]:
            value = 1.0
        else:
            value = -1.0

        
    backup_value(leaf, value)

# ── REPLACE Step 036 ──
def run_mcts(state, to_play, net, num_simulations, c_puct,
             add_noise=False, dirichlet_alpha=0.3, dirichlet_epsilon=0.25):
    root = make_mcts_node()
    root['board'] = state.copy()
    root['to_play'] = to_play

    for i in range(num_simulations):
        run_one_simulation(root, net, c_puct)

        # inject noise into root priors right after the first expansion
        if add_noise and i == 0 and root.get('is_expanded', False):
            legal_actions = list(root['children'].keys())
            noise = np.random.dirichlet([dirichlet_alpha] * len(legal_actions))
            for idx in range(len(legal_actions)):
                a = legal_actions[idx]
                child = root['children'][a]
                child['prior'] = (1 - dirichlet_epsilon) * child['prior'] + dirichlet_epsilon * noise[idx]

    return root



# Step 37 - visit_count_policy
def visit_count_policy(root, temperature=1.0):
    # TODO: convert root child visit counts into a length-7 probability vector over columns
    # pass
    acts=root['children'].keys()
    total=0
    probs=[0.0]*7
    
    # No children -> uniform distribution
    if len(acts)==0:
        return [1/7]*7

    if temperature == 0:
        maxi=float('-inf')
        best_act=None
        for act in acts:
            count=root['children'][act]['visit_count']
            if count > maxi:
                best_act=act
                maxi=count
        
        probs[best_act]=1.0
        return probs


    for act in acts:
        total+=(root['children'][act]['visit_count'])**(1/temperature)
    
    if total == 0:
        legal_actions=list(root['children'].keys())
        prob=1/len(legal_actions)

        for act in legal_actions:
            probs[i]=prob
        
        return probs
    
    for act in acts:
        probs[act]=(((root['children'][act]['visit_count'])**(1/temperature)) / total)
    
    return probs

# Step 38 - mcts_choose_action
def mcts_choose_action(state, to_play, net, num_simulations, c_puct, temperature=1.0):
    # TODO: Run MCTS at the given state and return (action, visit-count policy vector).
    # pass
    root  = run_mcts(state, to_play, net, num_simulations, c_puct)
    probs = visit_count_policy(root, temperature=temperature)
    tensors=torch.tensor(probs,dtype=torch.float32)
    act = torch.multinomial(tensors,1)

    return act.item(),np.array(probs)

# Step 39 - record_self_play_step
def record_self_play_step(history, board, policy, to_play):
    # TODO: append a dict with 'board', 'policy', 'to_play' to history and return history
    # pass
    bo=board.copy()
    po=policy.copy()
    # tp=to_play.copy()

    ans={'board':bo,'policy':po,'to_play':to_play}

    history.append(ans)

    return history

# Step 40 - play_self_play_game
def play_self_play_game(net, num_simulations, c_puct, temperature=1.0):
    # TODO: play one Connect-4 game with both sides driven by MCTS, recording every step
    # pass
    board = make_empty_board()
    to_play=1
    done=False
    history=[]

    while not done:
       act,probs =  mcts_choose_action(state=board, to_play=to_play, net=net, num_simulations=num_simulations, c_puct=c_puct, temperature=temperature)
    
       record_self_play_step(history, board=board, policy=probs, to_play=to_play)
       new_board,done,winner,next_player = step_env(board=board, column=act, player=to_play)
       to_play = next_player
       board=new_board

    return history,winner

# Step 41 - assign_value_targets
def assign_value_targets(history, winner):
    # TODO: return a new list of step dicts each annotated with a 'value' target in {-1.0, 0.0, 1.0}.
    # pass
    new_history = []

    for step in history:
        h=step.copy()
        if winner==0:
          h['value']=0.0
        
        else:
            v=0
            if h['to_play'] == winner:
                v=1.0
            elif h['to_play'] == other_player(winner):
                v=-1.0

            h['value']=v
        
        new_history.append(h)
    
    return new_history

# Step 42 - generate_self_play_batch
def choose_temperature(move_count):
    """High exploration early in the game, deterministic later."""
    return 1.0 if move_count < 10 else 0.2

def generate_self_play_batch_parallel(net, num_games, num_simulations, c_puct,
                                       temperature=1.0, batch_leaf_size=64):
    """Runs num_games self-play games concurrently, batching leaf evaluations."""
    games = []
    for _ in range(num_games):
        games.append({
            'board': make_empty_board(),
            'to_play': 1,
            'history': [],
            'done': False,
            'winner': 0,
            'move_count': 0,
        })

    pbar = tqdm(total=num_games, desc="self-play games", leave=False)
    prev_done = 0

    while any(not g['done'] for g in games):
        active = [g for g in games if not g['done']]

        # Build one MCTS root per active game, run simulations wave-by-wave,
        # batching leaf evaluations across ALL active games each wave.
        roots = []
        for g in active:
            root = make_mcts_node()
            root['board'] = g['board'].copy()
            root['to_play'] = g['to_play']
            roots.append(root)

        for sim in range(num_simulations):
            leaves, leaf_boards, leaf_players, terminal_leaves, terminal_values = [], [], [], [], []

            for root in roots:
                if 'is_expanded' not in root:
                    root['is_expanded'] = False
                leaf = select_leaf(root, c_puct)
                done, winner = is_terminal(leaf['board'])
                if done:
                    if winner == 0:
                        v = 0.0
                    elif winner == leaf['to_play']:
                        v = 1.0
                    else:
                        v = -1.0
                    terminal_leaves.append(leaf)
                    terminal_values.append(v)
                else:
                    leaves.append(leaf)
                    leaf_boards.append(leaf['board'])
                    leaf_players.append(leaf['to_play'])

            # one batched GPU call for all non-terminal leaves this wave
            if leaves:
                priors_list, values_list = evaluate_batch_with_network(net, leaf_boards, leaf_players)
                for leaf, priors, value in zip(leaves, priors_list, values_list):
                    expand_node(leaf, priors)
                    backup_value(leaf, value)

            for leaf, value in zip(terminal_leaves, terminal_values):
                backup_value(leaf, value)

            # add Dirichlet noise once, after first wave, per root
            if sim == 0:
                for root in roots:
                    if root.get('is_expanded', False):
                        legal_actions = list(root['children'].keys())
                        noise = np.random.dirichlet([0.3] * len(legal_actions))
                        for idx, a in enumerate(legal_actions):
                            child = root['children'][a]
                            child['prior'] = 0.75 * child['prior'] + 0.25 * noise[idx]

        # advance each active game one real move using its finished root
        for g, root in zip(active, roots):
            probs = visit_count_policy(root, temperature=temperature)
            act = int(np.random.choice(7, p=np.array(probs) / np.sum(probs)))
            record_self_play_step(g['history'], board=g['board'], policy=np.array(probs), to_play=g['to_play'])
            new_board, done, winner, next_player = step_env(g['board'], act, g['to_play'])
            g['board'] = new_board
            g['to_play'] = next_player
            g['done'] = done
            g['winner'] = winner
            g['move_count'] += 1

        done_count = sum(g['done'] for g in games)
        if done_count > prev_done:
            pbar.update(done_count - prev_done)
            prev_done = done_count

    pbar.close()

    buffer = []
    for g in games:
        labeled = assign_value_targets(g['history'], g['winner'])
        buffer.extend(labeled)
    return buffer


# Step 43 - value_loss_mse
import torch
def value_loss_mse(predicted_values, target_values):
    return torch.mean((predicted_values - target_values) ** 2)

# Step 44 - policy_loss_cross_entropy
import torch

def policy_loss_cross_entropy(predicted_log_probs, target_policy):
    prod = target_policy * predicted_log_probs
    prod = torch.where(target_policy > 0, prod, torch.zeros_like(prod))
    return -torch.mean(torch.sum(prod, dim=-1))

# Step 45 - l2_regularization_loss

def l2_regularization_loss(net):
    device = next(net.parameters()).device
    return sum((param ** 2).sum() for param in net.parameters() if param.requires_grad)


# Step 46 - combined_loss
def combined_loss(predicted_log_probs, predicted_values, target_policy, target_values, net, policy_weight=1.0, value_weight=1.0, l2_weight=1e-4):
    # TODO: combine policy CE, value MSE, and L2 reg into a single weighted training loss.
    # pass
    value_mse=value_loss_mse(predicted_values,target_values)
    l2_reg=l2_regularization_loss(net)
    policy_ce=policy_loss_cross_entropy(predicted_log_probs, target_policy)

    combined_loss=value_weight*value_mse + l2_weight*l2_reg + policy_weight*policy_ce
    parts={'policy':policy_ce,'value':value_mse,'l2':l2_reg}
    return (combined_loss,parts)

# Step 47 - encode_batch_states
def encode_batch_states(boards, to_plays):
    # TODO: encode each (board, to_play) and stack into a (B, C, 6, 7) float tensor
    # pass
    final_batch=[]
    for i in range(len(boards)):
      final_result=encode_board(boards[i], to_plays[i])
      final_batch.append(final_result)
    
    final_batch=np.stack((final_batch),axis=0).astype(np.float32)
    return torch.tensor(final_batch,dtype=torch.float32)

# Step 48 - iterate_minibatches
import random

def iterate_minibatches(buffer, batch_size, seed=None):
    """Yield shuffled minibatches of step dicts of size <= batch_size."""
    # TODO: shuffle indices and yield contiguous slices of the buffer
    # pass

    rng = np.random.default_rng(seed)

    n=len(buffer)
    indices=list(range(n))
    rng.shuffle(indices)

    for id in range(0,n,batch_size):
        batch_indices=indices[id:id+batch_size]
        yield[buffer[i] for i in batch_indices]
    
    # return batch

# Step 49 - training_step
def training_step(net, optimizer, minibatch, policy_weight=1.0, value_weight=1.0, l2_weight=1e-4):
    device = next(net.parameters()).device

    board = []
    to_play = []
    for step in minibatch:
        board.append(step['board'])
        to_play.append(step['to_play'])

    batch_size = len(minibatch)
    num_cols = 7

    policy_array = np.zeros((batch_size, num_cols), dtype=np.float32)
    for i in range(batch_size):
        step = minibatch[i]
        for j in range(num_cols):
            policy_array[i][j] = step['policy'][j]

    target_policy = torch.tensor(policy_array, dtype=torch.float32, device=device)

    value_array = np.zeros(batch_size, dtype=np.float32)
    for i in range(batch_size):
        step = minibatch[i]
        value_array[i] = step['value']

    target_values = torch.tensor(value_array, dtype=torch.float32, device=device)
    target_values = target_values.unsqueeze(1)

    encoded_board = encode_batch_states(board, to_play).to(device)

    logits, predicted_values = net(encoded_board)

    mask_list = []
    for i in range(len(board)):
        b = board[i]
        m = action_mask(b)
        m_tensor = torch.as_tensor(m, dtype=torch.bool)
        mask_list.append(m_tensor)

    masks = torch.stack(mask_list)
    masks = masks.to(device)

    masked_logits = logits.masked_fill(~masks, -1e9)
    predicted_log_probs = torch.log_softmax(masked_logits, dim=-1)

    total_loss, parts = combined_loss(
        predicted_log_probs=predicted_log_probs,
        predicted_values=predicted_values,
        target_policy=target_policy,
        target_values=target_values,
        net=net,
        policy_weight=policy_weight,
        value_weight=value_weight,
        l2_weight=l2_weight,
    )

    if not torch.isfinite(total_loss):
        print("NaN/Inf loss detected!")
        print("policy:", parts['policy'].item(), "value:", parts['value'].item(), "l2:", parts['l2'].item())
        raise RuntimeError("Non-finite loss — stopping before corrupting weights")

    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        'total': total_loss.item(),
        'policy': parts['policy'].item(),
        'value': parts['value'].item(),
        'l2': parts['l2'].item(),
    }

# Step 50 - training_epoch

# def training_epoch(net, optimizer, buffer, batch_size, policy_weight=1.0, value_weight=1.0, l2_weight=1e-4, seed=None):
#     all_total_loss = 0.0
#     all_l2_loss = 0.0
#     all_policy = 0.0
#     all_value = 0.0
#     num_batches = 0

#     n_batches_est = (len(buffer) + batch_size - 1) // batch_size
#     pbar = tqdm(iterate_minibatches(buffer, batch_size, seed),
#                 total=n_batches_est, desc="train epoch", leave=False)

#     for minibatch in pbar:
#         step = training_step(net, optimizer, minibatch, policy_weight, value_weight, l2_weight)
#         all_total_loss += step['total']
#         all_l2_loss += step['l2']
#         all_policy += step['policy']
#         all_value += step['value']
#         num_batches += 1
#         pbar.set_postfix(total=f"{step['total']:.3f}", pol=f"{step['policy']:.3f}", val=f"{step['value']:.3f}")

#     all_total_loss /= num_batches
#     all_l2_loss /= num_batches
#     all_policy /= num_batches
#     all_value /= num_batches

#     return {'policy': all_policy, 'l2': all_l2_loss, 'total': all_total_loss, 'value': all_value}

# --- REPLACE Step 50 (training_epoch) ---
def train_on_replay_buffer(net, optimizer, buffer, num_steps=250, batch_size=256,
                            policy_weight=1.0, value_weight=1.0, l2_weight=1e-4):
    """Uniformly samples random minibatches from the replay buffer for fixed gradient steps."""
    net.train()
    metrics_sum = {'total': 0.0, 'policy': 0.0, 'value': 0.0, 'l2': 0.0}
    
    pbar = tqdm(range(num_steps), desc="training steps", leave=False)
    for _ in pbar:
        # Uniform random sample from full buffer
        indices = np.random.choice(len(buffer), size=batch_size, replace=False)
        minibatch = [buffer[i] for i in indices]
        
        step_metrics = training_step(
            net, optimizer, minibatch, 
            policy_weight=policy_weight, value_weight=value_weight, l2_weight=l2_weight
        )
        
        for k in metrics_sum:
            metrics_sum[k] += step_metrics[k]
            
        pbar.set_postfix(
            total=f"{step_metrics['total']:.3f}", 
            pol=f"{step_metrics['policy']:.3f}", 
            val=f"{step_metrics['value']:.3f}"
        )

    return {k: v / num_steps for k, v in metrics_sum.items()}

# Step 51,52
def gated_train_loop(net, best_net, optimizer, num_iterations,
                      num_games, num_simulations, c_puct, batch_size,
                      num_epochs=1, temperature=1.0, eval_matches=100,
                      win_threshold=0.55, replay_buffer=None, buffer_cap=300_000):
    if replay_buffer is None:
        replay_buffer = []

    history = []
    outer = tqdm(range(num_iterations), desc="AlphaZero iterations")
    for iteration in outer:
        fresh = generate_self_play_batch_parallel(
            best_net, num_games, num_simulations, c_puct, temperature
        )
        replay_buffer.extend(fresh)
        if len(replay_buffer) > buffer_cap:
            replay_buffer = replay_buffer[-buffer_cap:]

        epoch_losses = []
        for ep in tqdm(range(num_epochs), desc="epochs", leave=False):
            epoch_losses.append(train_on_replay_buffer(net, optimizer, replay_buffer,num_steps=250, batch_size=batch_size))

        eval_result = match_win_rate(
            lambda s, p: greedy_agent_action(net, s, p),
            lambda s, p: greedy_agent_action(best_net, s, p),
            num_matches=eval_matches,
        )
        total_decisive = eval_result['wins'] + eval_result['losses']
        win_rate = eval_result['wins'] / total_decisive if total_decisive > 0 else 0.0
        promoted = win_rate >= win_threshold
        if promoted:
            best_net.load_state_dict(net.state_dict())

        record = {
            'iteration': iteration, 'buffer_size': len(replay_buffer),
            'losses': epoch_losses, 'eval': eval_result,
            'win_rate': win_rate, 'promoted': promoted,
        }
        history.append(record)
        log_metrics(record)
        if promoted:
            save_checkpoint(best_net, optimizer, iteration)
        if iteration % 10 == 0:
            save_checkpoint(net, optimizer, iteration, out_dir="checkpoints/periodic")
        outer.set_postfix(
            buf=len(replay_buffer),
            win_rate=f"{win_rate:.2f}",
            promoted="✓" if promoted else "✗",
            loss=f"{epoch_losses[-1]['total']:.3f}",
        )

    return history, replay_buffer

# Step 53 - random_policy_action
def random_policy_action(state, to_play, rng=None):
    # TODO: pick a uniformly random legal column on the given board
    # pass
    valid_cols = valid_moves(state)
    if(rng is None):
        rng = np.random.default_rng()
    
    act = rng.choice(valid_cols)
    
    return int(act)

# Step 54 - greedy_agent_action
def greedy_agent_action(net, state, to_play):
    # TODO: run one forward pass and return the argmax legal column for to_play.
    # pass
    device = next(net.parameters()).device
    encoded_board = board_to_torch_tensor(state, to_play).to(device)
    
    net=net.eval()

    with torch.no_grad():
      logits, predicted_values = net(encoded_board)

    mask  = action_mask(state)
    greedy_act = greedy_action_from_policy(logits,mask)

    return int(greedy_act)

# Step 55 - play_one_match
def play_one_match(agent_one, agent_two, starting_player=1):
    # TODO: play a full Connect-4 game between two callable agents and return the winner code.
    board = make_empty_board()
    current_player = starting_player

    done = False
    winner = 0

    while not done:
        if current_player == 1:
            col = agent_one(board, current_player)
        else:
            col = agent_two(board, current_player)

        board, done, winner, next_player = step_env(board, col, current_player)
        current_player = next_player

    return winner

# Step 56 - match_win_rate
def match_win_rate(agent_one, agent_two, num_matches, alternate_starts=True):
    # TODO: play num_matches games and tally wins, losses, draws for agent_one
    # pass
    player=1
    ans={'wins':0,'losses':0,'draws':0}
    for match in range(num_matches):
        winner = play_one_match(agent_one, agent_two, starting_player=player)
        if(winner==1):
            ans['wins']+=1
        elif(winner==2):
            ans['losses']+=1
        else:
            ans['draws']+=1

        if alternate_starts:
            player=other_player(player)
    
    return ans

# Step 57 - evaluate_against_random
def evaluate_against_random(net, num_matches, seed=None):
    # TODO: play num_matches between greedy net agent and a seeded random baseline
    # pass
    rng = np.random.default_rng(seed)

    def agent_one(state, to_play):
        return greedy_agent_action(net, state, to_play)

    def agent_two(state, to_play):
        return random_policy_action(state, to_play, rng)

    result = match_win_rate(agent_one, agent_two, num_matches, alternate_starts=True)

    return result


# ── ADD ──
import json, os, time

def save_checkpoint(net, optimizer, iteration, out_dir="checkpoints"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"net_iter_{iteration:05d}.pt")
    torch.save({
        'iteration': iteration,
        'model_state_dict': net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    return path

def log_metrics(metrics: dict, log_path="training_log.jsonl"):
    safe = json.loads(json.dumps(metrics, default=lambda o: float(o)))
    safe['timestamp'] = time.time()
    with open(log_path, "a") as f:
        f.write(json.dumps(safe) + "\n")


if __name__ == "__main__":
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True

    board = make_empty_board()
    print("Empty board shape:", board.shape, "dtype:", board.dtype)
    board = drop_piece(board, 3, 1)
    board = drop_piece(board, 3, 2)
    print("Legal moves after two drops:", valid_moves(board))
    print("Terminal?", is_terminal(board))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    net = build_policy_value_net(in_channels=2, hidden_channels=64, num_columns=7).to(device)
    best_net = build_policy_value_net(in_channels=2, hidden_channels=64, num_columns=7).to(device)
    best_net.load_state_dict(net.state_dict())

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.0)

    history, buffer = gated_train_loop(
        net, best_net, optimizer,
        num_iterations=200,
        num_games=32,
        num_simulations=200,
        c_puct=1.5,
        batch_size=256,
        num_epochs=2,
        eval_matches=30,
        win_threshold=0.55,
    )

    print(f"Training complete. Ran {len(history)} iterations.")
    print(f"Final buffer size: {len(buffer)}")
    print(f"Last iteration record: {history[-1]}")


