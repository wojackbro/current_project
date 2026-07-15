"""
Build a self-contained experiment.ipynb with all code embedded (no file dependencies).
Adds GPU support (auto-detects CUDA).
"""
import json, textwrap

with open('experiment.ipynb') as f:
    nb = json.load(f)

# ── Read source files ──────────────────────────────────────
with open('othello.py') as f:
    othello_src = f.read()
with open('model.py') as f:
    model_src = f.read()
with open('minmax.py') as f:
    minmax_src = f.read()
with open('training.py') as f:
    training_src = f.read()

# ── Modify model.py for GPU support ────────────────────────
# Add device attribute and .to(device) calls
model_src = model_src.replace(
    '        self.net = nn.Sequential(*layers)\n\n    def forward',
    '        self.net = nn.Sequential(*layers)\n'
    '        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
    '        self.to(self.device)\n\n    def forward'
)
model_src = model_src.replace(
    '        x = torch.FloatTensor(features).unsqueeze(0)\n'
    '        return self.forward(x).item()',
    '        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)\n'
    '        return self.forward(x).item()'
)
model_src = model_src.replace(
    '        x = torch.FloatTensor(np.array(features_list))\n'
    '        return self.forward(x).numpy()',
    '        x = torch.FloatTensor(np.array(features_list)).to(self.device)\n'
    '        return self.forward(x).cpu().numpy()'
)

# ── Modify training.py train_on_buffer for GPU ─────────────
training_src = training_src.replace(
    '    X, y = buffer.get_tensors()\n'
    '    dataset = TensorDataset(X, y)',
    '    X, y = buffer.get_tensors()\n'
    '    X, y = X.to(model.device), y.to(model.device)\n'
    '    dataset = TensorDataset(X, y)'
)

# ── Build the embedding code cell ──────────────────────────
# Combine all sources into one block
imports_block = textwrap.dedent("""\
import sys, os, time, warnings
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

print(f"NumPy  {np.__version__}")
print(f"PyTorch {torch.__version__}")
# Safe device detection (handles Kaggle CUDA mismatch)
try:
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if DEVICE.type == 'cuda':
        torch.zeros(1).to(DEVICE)  # test CUDA actually works
except:
    DEVICE = torch.device('cpu')
print(f"Device: {DEVICE}")
""")

# ── Strip local-file imports from embedded sources ─────
# These would trigger imports from filesystem instead of using inlined classes
for name in ['minmax_src', 'training_src']:
    src = locals()[name]
    cleaned_lines = []
    for line in src.split('\n'):
        stripped = line.strip()
        # Skip "from othello/model/minmax import ..." and "from training import ..."
        if stripped.startswith('from othello ') or stripped.startswith('from model ') \
           or stripped.startswith('from minmax ') or stripped.startswith('from training '):
            continue
        cleaned_lines.append(line)
    locals()[name] = '\n'.join(cleaned_lines)

full_code = imports_block + "\n\n" + othello_src + "\n\n" + model_src + "\n\n" + minmax_src + "\n\n" + training_src

# Split into lines for notebook JSON format
source_lines = []
for line in full_code.split('\n'):
    source_lines.append(line + '\n')

embed_cell = {
    "cell_type": "code",
    "execution_count": None,
    "id": "all_code",
    "metadata": {},
    "outputs": [],
    "source": source_lines,
}

# ── Insert the embed cell after the first code cell ────────
# Find index of first code cell (Setup & Imports)
first_code_idx = None
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        first_code_idx = i
        break

# Also update the device print in the original import cell
if first_code_idx is not None:
    old_cell = nb['cells'][first_code_idx]
    # Keep core library imports, strip only local file imports
    new_source = []
    skip_continuation = False
    for line in old_cell['source']:
        stripped = line.strip()
        if stripped.startswith('from othello ') or stripped.startswith('from model ') \
           or stripped.startswith('from minmax ') or stripped.startswith('from training '):
            if stripped.endswith('('):
                skip_continuation = True
            continue
        if skip_continuation:
            if stripped.endswith(')'):
                skip_continuation = False
            continue
        if 'Device: cpu' in line:
            continue
        new_source.append(line)
    
    old_cell['source'] = new_source

# Insert the embed cell right after the first code cell
nb['cells'].insert(first_code_idx + 1, embed_cell)

# ── Also fix the model_demo cell to handle device ─────────
# Find cell that creates OthelloMLP demo
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    if 'model_demo = OthelloMLP(' in src:
        c['source'] = [
            "model_demo = OthelloMLP(board_size=6, hidden_size=256, num_blocks=3, dropout=0.1)\n",
            "print(model_demo)\n",
            "print(f\"\\nTotal parameters: {sum(p.numel() for p in model_demo.parameters()):,}\")\n",
            "\n",
            "dummy = np.zeros(37, dtype=np.float32)\n",
            "print(f\"Evaluation of empty board: {model_demo.evaluate(dummy):.4f}\")\n",
        ]
        break

# ── Save ───────────────────────────────────────────────────
with open('experiment_colab.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print("Written experiment_colab.ipynb")
print(f"Cells: {len(nb['cells'])}  Embed cell size: {len(source_lines)} lines")
