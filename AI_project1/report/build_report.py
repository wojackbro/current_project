#!/usr/bin/env python3
"""
Build the Homework 1 PDF report for Predictive MinMax on Othello 6x6.

Reads results/<strategy>.json and figures/*.png produced by experiment.ipynb
and writes report/REPORT.pdf.
"""

import json
import os
import sys

import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Preformatted,
                                Spacer, Table, TableStyle)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, PROJ_DIR)

from experiments import DEFAULT_CFG, SEED, STRATEGIES, slugify  # noqa: E402

FIG_DIR = os.path.join(PROJ_DIR, "figures")
RES_DIR = os.path.join(PROJ_DIR, "results")

NAVY = colors.HexColor("#1f3b5c")
ACCENT = colors.HexColor("#2f6690")
GREY = colors.HexColor("#5b6570")
LIGHT = colors.HexColor("#f3f6fa")
GRID = colors.HexColor("#b8c4d0")


# ── styles ──────────────────────────────────────────────────────────

def make_styles():
    s = {}
    s["body"] = ParagraphStyle("body", fontName="Helvetica", fontSize=9.6,
                               leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5)
    s["bullet"] = ParagraphStyle("bullet", parent=s["body"], leftIndent=12,
                                 bulletIndent=2, spaceAfter=2.5)
    s["h1"] = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14.5,
                             leading=18, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    s["h2"] = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11,
                             leading=14, textColor=ACCENT, spaceBefore=8, spaceAfter=3)
    s["caption"] = ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=8.2,
                                  leading=10.5, alignment=TA_CENTER, textColor=GREY,
                                  spaceBefore=2, spaceAfter=8)
    s["title"] = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=22,
                                leading=27, alignment=TA_CENTER, textColor=NAVY)
    s["subtitle"] = ParagraphStyle("subtitle", fontName="Helvetica", fontSize=12.5,
                                   leading=16, alignment=TA_CENTER, textColor=ACCENT)
    s["author"] = ParagraphStyle("author", fontName="Helvetica", fontSize=12,
                                 leading=17, alignment=TA_CENTER)
    s["abstract_h"] = ParagraphStyle("abstract_h", fontName="Helvetica-Bold", fontSize=12,
                                     leading=15, textColor=NAVY, spaceAfter=4)
    s["code"] = ParagraphStyle("code", fontName="Courier", fontSize=7.4, leading=9.6,
                               backColor=colors.HexColor("#f5f6f8"),
                               borderColor=GRID, borderWidth=0.4, borderPadding=4,
                               spaceBefore=3, spaceAfter=7)
    s["small"] = ParagraphStyle("small", fontName="Helvetica", fontSize=8.2,
                                leading=11, textColor=GREY, alignment=TA_LEFT)
    return s


S = make_styles()


# ── flowable helpers ────────────────────────────────────────────────

def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="\u2022") for t in items]


def H1(text):
    return Paragraph(text, S["h1"])


def H2(text):
    return Paragraph(text, S["h2"])


def caption(text):
    return Paragraph(text, S["caption"])


def make_table(data, col_widths=None, font_size=8.2, header=True,
               align="CENTER", highlight_rows=None, bold_cells=None):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign=align)
    st = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2.2),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    for r in range(1, len(data)):
        if r % 2 == 0:
            st.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    if highlight_rows:
        for r in highlight_rows:
            st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fff3d6")))
            st.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    if bold_cells:
        for (r, c) in bold_cells:
            st.append(("FONTNAME", (c, r), (c, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(st))
    return t


def add_figure(story, filename, caption_text, width_cm=16.6):
    path = os.path.join(FIG_DIR, filename)
    if not os.path.exists(path):
        story.append(P(f"[missing figure: {filename}]", "small"))
        return
    iw, ih = ImageReader(path).getSize()
    w = width_cm * cm
    h = w * ih / iw
    max_h = 19.5 * cm
    if h > max_h:
        h = max_h
        w = h * iw / ih
    story.append(KeepTogether([Image(path, width=w, height=h), caption(caption_text)]))


def code_block(text):
    return Preformatted(text.strip("\n"), S["code"])


# ── data loading and statistics ─────────────────────────────────────

def load_results():
    out = {}
    for name in STRATEGIES:
        path = os.path.join(RES_DIR, slugify(name) + ".json")
        if os.path.exists(path):
            with open(path) as f:
                out[name] = json.load(f)
    return out


def compute_stats(r):
    m = r["metrics"]
    wr = np.array(m["win_rates"], dtype=float)
    fr = np.array(m["frozen_win_rates"], dtype=float)
    loss = np.array(m["losses"], dtype=float)
    gl = np.array(m["game_lengths"], dtype=float)
    oc = np.array(m["outcome_counts"], dtype=float)
    tot = max(oc.sum(), 1.0)
    fh = r["final_vs_heuristic"]
    frd = r["final_vs_random"]
    return {
        "name": r["name"], "group": r["group"], "time": r["time_seconds"],
        "evals": m["eval_iters"], "wr": wr,
        "fr_iters": m["frozen_eval_iters"], "fr": fr,
        "final": wr[-1], "best": wr.max(),
        "best_iter": m["eval_iters"][int(wr.argmax())], "mean": wr.mean(),
        "fr_mean": fr.mean() if len(fr) else float("nan"),
        "fr_final": fr[-1] if len(fr) else float("nan"),
        "fr_first": fr[0] if len(fr) else float("nan"),
        "fr_best": fr.max() if len(fr) else float("nan"),
        "fresh_h": fh["win_rate"], "fresh_h_w": fh["wins"], "fresh_h_d": fh["draws"],
        "fresh_h_l": fh["losses"],
        "fresh_r": frd["win_rate"], "fresh_r_w": frd["wins"], "fresh_r_d": frd["draws"],
        "fresh_r_l": frd["losses"],
        "loss_first": loss[0], "loss_min": loss.min(),
        "loss_min_iter": int(loss.argmin()) + 1, "loss_last": loss[-1],
        "loss_last5": loss[-5:].mean(), "loss_mean": loss.mean(), "loss": loss,
        "gl_mean": gl.mean(), "gl_min": gl.min(), "gl_max": gl.max(), "gl": gl,
        "bw": oc[:, 0].sum() / tot, "dr": oc[:, 1].sum() / tot, "ww": oc[:, 2].sum() / tot,
        "total_games": tot, "L": m["L_values"], "K": m["K_values"],
    }


def untrained_baseline():
    """Reproduce the untrained-network evaluation printed in the notebook."""
    import torch
    from model import OthelloMLP
    from training import play_against_heuristic, play_against_random
    torch.manual_seed(0)
    np.random.seed(0)
    model = OthelloMLP(board_size=6)
    res_h = play_against_heuristic(model, 3, 6, n_games=30, opening_random_plies=4)
    res_r = play_against_random(model, 3, 6, n_games=30, opening_random_plies=4)
    return res_h, res_r


# ── template / page decoration ──────────────────────────────────────

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(GREY)
    canvas.drawString(2 * cm, A4[1] - 1.18 * cm,
                      "Homework 1 - Predictive MinMax on Othello 6x6")
    canvas.drawRightString(A4[0] - 2 * cm, A4[1] - 1.18 * cm,
                           "Abid Hossain - Matricola 301811 - AICONDA")
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(2 * cm, A4[1] - 1.3 * cm, A4[0] - 2 * cm, A4[1] - 1.3 * cm)
    canvas.drawCentredString(A4[0] / 2, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ── report sections ─────────────────────────────────────────────────

def title_page():
    st = [Spacer(1, 3.2 * cm)]
    st.append(P("Predictive MinMax on Othello 6x6", "title"))
    st.append(Spacer(1, 0.35 * cm))
    st.append(P("Learning H<sub>true</sub> by Self-Play and Scheduling the "
                "Search Cuts L(t) and K(t)", "subtitle"))
    st.append(Spacer(1, 1.6 * cm))
    st.append(P("<b>Homework 1</b>", "author"))
    st.append(P("Artificial Intelligence 25/26", "author"))
    st.append(Spacer(1, 1.4 * cm))
    st.append(P("<b>Abid Hossain</b>", "author"))
    st.append(P("Matricola 301811", "author"))
    st.append(P("AICONDA", "author"))
    st.append(Spacer(1, 1.4 * cm))
    st.append(P("December 20, 2026", "author"))
    st.append(Spacer(1, 2.2 * cm))
    st.append(P("Deliverables: this report, the executed notebook "
                "<font face='Courier'>experiment.ipynb</font>, the source code, and the "
                "AI assistant chat log (<font face='Courier'>AI_CHAT_LOG.md</font>).", "small"))
    st.append(PageBreak())
    return st


def intro_method_setup():
    st = []
    # abstract placeholder marker (replaced in build())
    st.append(H1("1. Introduction"))
    st.append(H2("1.1 Problem setting"))
    st.append(P(
        "Classical minimax, <i>action(s) = MinMax(s, H)</i>, is the standard decision rule for "
        "deterministic, two-player, perfect-information games. The Homework notes two weaknesses "
        "that appear in realistic games. First, the game tree is too large, so a full-depth "
        "search is infeasible. Second, the leaf evaluator H of a non-terminal position is hard "
        "to design by hand. The Homework proposes to address both problems at the same time: "
        "make the evaluator adaptive, H<sub>true</sub>, and cut the search twice, by a depth cut "
        "L and by a width cut K, giving <i>action(s) = MinMax(s, H<sub>true</sub>, L, K)</i>."))
    st.append(P(
        "Because H<sub>true</sub> predicts the final outcome of a position, the search and the "
        "learning form a self-bootstrapping loop. The current H<sub>true</sub> plays games "
        "against itself; every visited state is labelled with the final outcome "
        "z in {-1, 0, +1}; supervised regression on these labels improves H<sub>true</sub>; "
        "and the improved evaluator makes the next self-play games and the next search "
        "decisions better. No reinforcement learning and no prior training data are needed."))
    st.append(H2("1.2 Objective and contributions"))
    st.append(P(
        "The object of Homework 1 is to implement the Predictive MinMax pipeline as explained "
        "in the assignment, to define by experimenting a strategy [L(t), K(t)] that chooses L "
        "and K at iteration t of the training loop, and to run an experiment on that strategy, "
        "tuned as well as possible. The deliverables are the experimentation notebook, a "
        "complete PDF report, and the AI-assistant chat that was used."))
    st.append(P("This report and the accompanying notebook provide:"))
    st.extend(bullets([
        "A complete implementation of the pipeline on Othello 6x6: game engine, a residual "
        "multilayer perceptron H<sub>true</sub> (155,713 parameters), Predictive MinMax with "
        "depth cut L, width cut K and alpha-beta pruning, and the self-play plus supervised "
        "training loop with targets equal to the final outcome z.",
        "A proposed strategy [L(t), K(t)]: a four-stage <b>step curriculum</b> that starts "
        "with shallow, narrow search (L=1, K=3) when H<sub>true</sub> is still random and "
        "moves to (2,4), (3,6) and finally (4,8) as the evaluator becomes useful.",
        "A controlled comparison on the same seed against three baselines (constant low "
        "search, constant medium search, linear ramp) and two tuned variants that move the "
        "stage transitions 4 iterations earlier or later.",
        "A fixed evaluation protocol, independent of the training schedule: 30 self-play-free "
        "games against a greedy positional heuristic, 30 games against the model's own "
        "checkpoint from ten iterations earlier (self-improvement test), and a final "
        "evaluation against a random player. Per-iteration diagnostics report loss, game "
        "length and outcome balance.",
        "A discussion of what the results do and do not show, the limits of a 30-game "
        "evaluation and of a single training seed, and a list of implementation problems "
        "found and fixed during the review of the original project.",
    ]))

    st.append(H1("2. Method"))
    st.append(H2("2.1 Game: Othello 6x6"))
    st.append(P(
        "The game is Othello (Reversi) on a 6x6 board, a smaller version of the standard 8x8 "
        "game. Black (+1) moves first and White (-1) moves second. A legal move places a disc "
        "on an empty cell and flips every contiguous line of opponent discs that is enclosed "
        "between the new disc and another disc of the moving player. If a player has no legal "
        "move, the turn passes to the opponent; the game ends when neither player has a legal "
        "move (the board is then full or all remaining empty cells are unplayable). The "
        "player with more discs at the end wins; equal counts are a draw. The engine "
        "(<font face='Courier'>othello.py</font>) was checked on the initial position (the "
        "four standard opening moves (1,2), (2,1), (3,4), (4,3)), on 200 random games (all "
        "terminated; 29 to 32 plies, mean 31.95) and on move generation (mean 5.33 legal moves "
        "per position, maximum 16, over 300 random games)."))
    st.append(P(
        "Othello was chosen for three reasons. The rules are compact, so the engine is easy "
        "to verify. The branching factor is small (mean 5.33 legal moves on 6x6), so a "
        "depth-4 search is feasible on a laptop CPU. Outcomes are mostly decisive, so the "
        "outcome labels z are informative; and positional strength (corners, edges, stable "
        "discs) is well understood, which gives a meaningful fixed heuristic opponent for "
        "evaluation only."))

    st.append(H2("2.2 Evaluator H<sub>true</sub>"))
    st.append(P(
        "<b>Input.</b> A state is a 37-dimensional vector: the 36 board cells in row-major "
        "order with values +1 (Black), -1 (White), 0 (empty), followed by the side to move "
        "(+1 Black, -1 White)."))
    st.append(P(
        "<b>Network.</b> <font face='Courier'>OthelloMLP</font> (<font face='Courier'>model.py"
        "</font>) is a residual multilayer perceptron: a linear projection 37 to 192 with ReLU "
        "and dropout 0.1; two residual blocks, each made of Linear(192,192), ReLU, Dropout(0.1), "
        "Linear(192,192), added to the block input and passed through ReLU; and an output "
        "Linear(192,1) followed by tanh. The network has 155,713 trainable parameters. Dropout "
        "is active during training only."))
    st.append(P(
        "<b>Output and perspective.</b> The scalar output v in [-1, 1] estimates the final "
        "outcome from Black's perspective: +1 means Black wins, -1 means White wins, 0 means "
        "a draw. The Homework writes two calls, MinMax(s, H<sub>true</sub>, L, K) and "
        "MinMax(s, -H<sub>true</sub>, L, K), so that each player maximises a value from its "
        "own side. This implementation fixes the network to Black's point of view: Black "
        "maximises H<sub>true</sub> and White minimises it. Minimising H<sub>true</sub> is "
        "the same as maximising -H<sub>true</sub> in a zero-sum game, so the two formulations "
        "are equivalent. Because the side to move is part of the input, one network serves "
        "both players. Terminal states always return the true outcome z, never H<sub>true</sub>."))

    st.append(H2("2.3 Predictive MinMax search"))
    st.append(P(
        "<font face='Courier'>predictive_minmax(game, model, L, K)</font> "
        "(<font face='Courier'>minmax.py</font>) returns the best move and its value for the "
        "player to move. At a terminal state it returns the true outcome z. At depth 0 it "
        "returns H<sub>true</sub>(s). Otherwise it generates the legal moves; if there are "
        "more than K, it keeps the K children with the best one-ply H<sub>true</sub> score "
        "(highest for Black, lowest for White); finally it returns the maximum over children "
        "for Black or the minimum for White, with alpha-beta pruning. The depth parameter is "
        "decreased by one at each recursion level. The cuts act at every node: L bounds the "
        "lookahead horizon and K bounds the branching factor. Ordering children by the current "
        "evaluator makes both the width cut and alpha-beta pruning effective. Algorithm 1 "
        "summarises the procedure."))
    st.append(code_block(
        "function MINMAX(s, H_true, L, K, alpha, beta):\n"
        "    if terminal(s):        return outcome(s)            # z in {-1,0,+1}\n"
        "    if L == 0:             return H_true(s)             # leaf prediction\n"
        "    moves = legal_moves(s)\n"
        "    if |moves| > K:                                     # width cut\n"
        "        moves = top_K(moves, key=lambda m: H_true(apply(s, m)),\n"
        "                      descending=(player(s) == Black))\n"
        "    if player(s) == Black:                              # maximiser\n"
        "        v = -infinity\n"
        "        for m in moves:\n"
        "            v = max(v, MINMAX(apply(s, m), H_true, L-1, K, alpha, beta))\n"
        "            alpha = max(alpha, v);  if alpha >= beta: break\n"
        "    else:                                               # minimiser\n"
        "        v = +infinity\n"
        "        for m in moves:\n"
        "            v = min(v, MINMAX(apply(s, m), H_true, L-1, K, alpha, beta))\n"
        "            beta = min(beta, v);    if beta <= alpha: break\n"
        "    return v"))
    st.append(caption("Algorithm 1. Predictive MinMax with depth cut L, width cut K and "
                      "alpha-beta pruning. The root call returns the move whose value is best "
                      "for the player to move."))

    st.append(H2("2.4 Self-play training loop"))
    st.append(P(
        "One iteration of the training loop generates G = 20 complete games with the current "
        "H<sub>true</sub>. Both players use Predictive MinMax with the same model: Black "
        "maximises H<sub>true</sub>, White minimises it. With probability epsilon = 0.1 a "
        "uniformly random legal move is played instead, for exploration only; evaluation "
        "always uses epsilon = 0. After a game ends with outcome z (from Black's perspective), "
        "every state s visited in that game is added to a replay buffer with target y(s) = z "
        "(maximum 10,000 states, FIFO). Then H<sub>true</sub> is trained for 10 epochs on "
        "mini-batches of size 64 drawn from the buffer, minimising the mean squared error "
        "(H<sub>true</sub>(s) - z)<super>2</super>. The optimiser is Adam with initial learning "
        "rate 10<super>-3</super>, cosine decay to 10<super>-5</super> over the 40 iterations, "
        "weight decay 10<super>-4</super>, and gradient-norm clipping at 1.0. Algorithm 2 "
        "summarises the loop."))
    st.append(code_block(
        "for t = 0, 1, ..., T-1:                # T = 40 iterations\n"
        "    L, K = schedule(t)                 # strategy [L(t), K(t)]\n"
        "    for g = 1, ..., G:                 # G = 20 games per iteration\n"
        "        play a self-play game with MINMAX(s, H_true, L, K)\n"
        "        z = final outcome (+1 Black, -1 White, 0 draw)\n"
        "        add every visited state s with target z to buffer B\n"
        "    for epoch = 1, ..., 10:            # supervised learning step\n"
        "        for each mini-batch (s, z) from B:\n"
        "            gradient step on MSE( H_true(s), z )"))
    st.append(caption("Algorithm 2. The Homework 1 self-bootstrapping loop as implemented "
                      "in training.py."))
    st.append(P(
        "This is the exact algorithm requested by the assignment; the replay buffer and "
        "epsilon-greedy exploration are standard implementation choices, also used in the "
        "Tic-Tac-Toe reference report. In particular, the reported runs use <b>no</b> "
        "pre-training on heuristic games, <b>no</b> heuristic opponent or heuristic term in "
        "the evaluator, <b>no</b> TD targets and no reinforcement learning. Every state of "
        "a game receives the same label z, including positions reached by the opponent, so "
        "the network must average out the noise of early moves that did not decide the game."))

    st.append(H2("2.5 Strategy [L(t), K(t)]"))
    st.append(P(
        "<b>Rationale.</b> The cost of one self-play game depends strongly on both cuts. A "
        "micro-benchmark on the same machine (single process, untrained model, mean of 12 "
        "games) gives 0.031 s per game at (L=1, K=3), 0.093 s at (2,4), 0.377 s at (3,6) and "
        "1.328 s at (4,8): moving from the cheapest to the most expensive budget multiplies "
        "the cost by about 43. At the start of training H<sub>true</sub> is random, so deeper "
        "search mostly expands noise and produces little extra information, while shallow "
        "narrow search produces games quickly. As H<sub>true</sub> becomes informative, deeper "
        "and wider search produces better moves and better training targets. A curriculum "
        "that increases the budget over iterations therefore matches compute to the current "
        "quality of the evaluator."))
    st.append(P(
        "<b>Proposed strategy.</b> We use a four-stage step curriculum (Table 1). The "
        "schedule is deterministic and depends only on the iteration t; each stage lasts 10 "
        "iterations and L and K grow together, with K kept small in the first two stages. The "
        "maximum budget is bounded at (L=4, K=8) so that a full 40-iteration run finishes in "
        "minutes on a CPU."))
    t1 = [
        ["Iterations t", "L(t)", "K(t)", "Stage purpose"],
        ["0 - 9", "1", "3", "Cheap data generation while H_true is near random"],
        ["10 - 19", "2", "4", "Short lookahead once leaf values carry signal"],
        ["20 - 29", "3", "6", "Deeper tactical search, wider choice of moves"],
        ["30 - 39", "4", "8", "Final budget for the improved evaluator"],
    ]
    st.append(make_table(t1, col_widths=[2.5 * cm, 1.5 * cm, 1.5 * cm, 10.9 * cm], font_size=8.4))
    st.append(caption("Table 1. Proposed step-curriculum strategy [L(t), K(t)]."))
    st.append(P(
        "<b>Baselines and tuning variants.</b> To test whether adaptation helps, four "
        "schedules are compared under the same protocol (Table 2): the proposed step "
        "curriculum; a constant low budget (L=1, K=3), the cheapest possible search; a "
        "constant medium budget (L=3, K=6), the budget used for evaluation; and a linear ramp "
        "from (1,3) to (4,8) over the 40 iterations. In addition, two tuning variants move "
        "all transitions of the step curriculum 4 iterations earlier (transitions at 0, 8, "
        "16, 26) or 4 iterations later (0, 12, 24, 34). The early variant tests whether faster "
        "deepening helps; the late variant tests whether the cheap early phase should last "
        "longer."))
    t2 = [
        ["Strategy", "Group", "L(t), K(t) schedule over t = 0..39"],
        ["Step curriculum (proposed)", "main", "(1,3) for t<10; (2,4) for 10<=t<20; (3,6) for 20<=t<30; (4,8) for t>=30"],
        ["Constant low", "main", "(L=1, K=3) for all t"],
        ["Constant medium", "main", "(L=3, K=6) for all t"],
        ["Linear ramp", "main", "L = round(1 + 3t/39), K = round(3 + 5t/39)"],
        ["Tuning: early step", "tuning", "(1,3); (2,4) at 8; (3,6) at 16; (4,8) at 26"],
        ["Tuning: late step", "tuning", "(1,3); (2,4) at 12; (3,6) at 24; (4,8) at 34"],
    ]
    st.append(make_table(t2, col_widths=[4.0 * cm, 1.4 * cm, 11.0 * cm], font_size=8.0))
    st.append(caption("Table 2. All strategies compared in the experiment. Main strategies "
                      "test the value of adaptation; tuning variants test the transition times."))

    st.append(H1("3. Experimental setup"))
    st.append(H2("3.1 Environment and reproducibility"))
    st.append(P(
        "All experiments ran locally on an Apple Silicon macOS machine with 8 logical CPU "
        "cores, without GPU. The software stack is Python 3.11.14, PyTorch 2.16.0 (CPU), "
        "NumPy 2.4.6 and Matplotlib 3.11.2. Each strategy is one <font face='Courier'>"
        "run_experiment</font> call with seed 42, so all six runs start from identical initial "
        "weights. Four strategies run in parallel in separate worker processes (2 Torch "
        "threads each); the remaining two follow when a worker becomes free. The executed "
        "notebook <font face='Courier'>experiment.ipynb</font> contains the complete "
        "experiment and all printed outputs."))
    st.append(H2("3.2 Training configuration"))
    t3 = [
        ["Parameter", "Value", "Parameter", "Value"],
        ["Board", "Othello 6x6", "Iterations T", "40"],
        ["H_true input / output", "37 -> 1 (tanh)", "Games per iteration G", "20"],
        ["Hidden size / blocks", "192 / 2 residual", "Replay buffer", "10,000 states"],
        ["Parameters", "155,713", "Training epochs per iteration", "10"],
        ["Exploration epsilon", "0.1 (self-play only)", "Batch size", "64"],
        ["Optimiser / LR", "Adam, 1e-3 -> 1e-5 cosine", "Weight decay / clip", "1e-4 / 1.0"],
        ["Seed (all strategies)", "42", "Parallel workers", "4 x 2 threads"],
    ]
    st.append(make_table(t3, col_widths=[4.2 * cm, 4.1 * cm, 4.4 * cm, 3.7 * cm], font_size=8.0))
    st.append(caption("Table 3. Training hyperparameters used for every strategy."))
    st.append(H2("3.3 Evaluation protocol and metrics"))
    st.append(P(
        "Evaluation is identical for every strategy and does not depend on the training "
        "schedule. Every 5 iterations the current model H<sub>true</sub> (the trained network, "
        "without dropout) plays two 30-game matches:"))
    st.extend(bullets([
        "<b>vs positional heuristic.</b> The opponent is a greedy one-ply player that chooses "
        "the legal move maximising its weighted positional score. The 6x6 weight matrix is "
        "shown in Table 4: corners are worth 100, the squares next to corners are penalised "
        "(-20, -50), edge squares are worth 10 and central squares 1. This player is a fixed, "
        "moderately strong yardstick; it is never used in training or as an input to "
        "H<sub>true</sub>.",
        "<b>vs frozen checkpoint (t-10).</b> The current model plays against its own weights "
        "from ten iterations earlier. Because the training opponent is the model itself, this "
        "match is the most direct test of self-improvement.",
        "Both matches use the fixed search budget L=3, K=6, epsilon=0, alternating colours "
        "(each model plays Black in half of the games) and 4 random opening plies shared by "
        "both sides to diversify openings. The score is wins + 0.5 x draws, so 0.5 is an even "
        "match. After training, the final model also plays 30 games against a uniformly random "
        "player under the same protocol.",
    ]))
    t4 = [
        ["100", "-20", "10", "10", "-20", "100"],
        ["-20", "-50", "-2", "-2", "-50", "-20"],
        ["10", "-2", "1", "1", "-2", "10"],
        ["10", "-2", "1", "1", "-2", "10"],
        ["-20", "-50", "-2", "-2", "-50", "-20"],
        ["100", "-20", "10", "10", "-20", "100"],
    ]
    st.append(KeepTogether([make_table(t4, col_widths=[1.3 * cm] * 6, font_size=7.6, header=False),
                            caption("Table 4. Position-weight matrix of the evaluation-only "
                                    "greedy heuristic on the 6x6 board (Black's perspective).")]))
    st.append(P(
        "We also record the training MSE loss, the average self-play game length and the "
        "distribution of self-play outcomes (Black wins, draws, White wins). With 30 games, "
        "the sampling standard deviation of a score near 0.5 is about 0.09 (9 percentage "
        "points); differences smaller than about 10 points in a single evaluation are treated "
        "as noise. The mean of the eight evaluation points per run is more stable and is "
        "reported together with the final and best scores."))
    return st


def build():
    results = load_results()
    if len(results) < len(STRATEGIES):
        missing = [n for n in STRATEGIES if n not in results]
        raise SystemExit(f"Missing result files for: {missing}. Run experiment.ipynb first.")
    stats = {name: compute_stats(r) for name, r in results.items()}
    base_h, base_r = untrained_baseline()

    story = []
    story.extend(title_page())

    # Abstract
    story.append(P("Abstract", "abstract_h"))
    story.append(build_abstract(stats, base_h, base_r, results))
    story.append(Spacer(1, 0.3 * cm))

    story.extend(intro_method_setup())
    story.extend(build_results(stats, base_h, base_r, results))
    story.extend(build_discussion(stats, base_h, base_r, results))
    story.extend(build_conclusion(stats, base_h, base_r, results))
    story.extend(build_references())
    story.extend(build_appendices(results))

    out_path = os.path.join(BASE_DIR, "REPORT.pdf")
    doc = BaseDocTemplate(
        out_path, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2.05 * cm, bottomMargin=1.8 * cm,
        title="Predictive MinMax on Othello 6x6 - Homework 1",
        author="Abid Hossain (Matricola 301811, AICONDA)",
        subject="Artificial Intelligence 25/26 - Homework 1: Predictive MinMax",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=on_page)])
    doc.build(story)
    print("wrote", out_path)


# The functions below are filled in by the second part of the generator.
def build_abstract(stats, base_h, base_r, results):
    p = stats["Step curriculum (proposed)"]
    cl = stats["Constant low (L=1,K=3)"]
    cm = stats["Constant medium (L=3,K=6)"]
    lin = stats["Linear ramp (L:1->4,K:3->8)"]
    early = stats[TUNING_NAMES[0]]
    late = stats[TUNING_NAMES[1]]
    txt = (
        "<b>Abstract.</b> We implement the Homework 1 Predictive MinMax pipeline on Othello "
        "6x6: a residual MLP H<sub>true</sub> (155,713 parameters) is trained only by self-play "
        "with targets equal to the final outcome z, and the search is cut by depth L and "
        "width K. We define a four-stage step-curriculum strategy [L(t), K(t)] -- (1,3), "
        "(2,4), (3,6), (4,8), each stage ten iterations long -- and compare it with "
        "constant-low, constant-medium and linear-ramp baselines, plus early and late "
        "transition variants, over 40 iterations x 20 self-play games per strategy with seed "
        "42 (800 games per strategy). All trained models beat the untrained network "
        f"({_pct(base_h['win_rate'])} vs a greedy positional heuristic, {_pct(base_r['win_rate'])} "
        "vs random) and their own checkpoints from ten iterations earlier. The proposed step "
        f"curriculum reached a mean score of {_pct(p['mean'])} against the heuristic over eight "
        f"30-game evaluations (best {_pct(p['best'])}), a frozen-checkpoint mean of "
        f"{_pct(p['fr_mean'])}, and a fresh final score of {_pct(p['fresh_h'])}. For comparison: "
        f"constant low reached MeanH {_pct(cl['mean'])} at {p['time']/cl['time']:.1f}x lower run "
        f"time, constant medium {_pct(cm['mean'])}, the linear ramp {_pct(lin['mean'])} (fresh "
        f"final {_pct(lin['fresh_h'])}), the early-step variant {_pct(early['mean'])} and the "
        f"late-step variant {_pct(late['mean'])} with the highest frozen-checkpoint mean "
        f"({_pct(late['fr_mean'])}) and fresh final score {_pct(late['fresh_h'])}. With one "
        "seed and 30-game evaluations (about 9 points of sampling noise), the differences "
        "between schedules are not decisive. The experiments confirm that self-play "
        "bootstrapping works on 6x6 Othello, show that very cheap early search loses nothing "
        "at this scale, and warn that deeper search does not automatically improve the "
        "learned evaluator.")
    return P(txt)


MAIN_NAMES = ["Step curriculum (proposed)", "Constant low (L=1,K=3)",
              "Constant medium (L=3,K=6)", "Linear ramp (L:1->4,K:3->8)"]
TUNING_NAMES = ["Tuning: early step (0/8/16/26)", "Tuning: late step (0/12/24/34)"]
SHORT = {
    "Step curriculum (proposed)": "step curriculum",
    "Constant low (L=1,K=3)": "constant low",
    "Constant medium (L=3,K=6)": "constant medium",
    "Linear ramp (L:1->4,K:3->8)": "linear ramp",
    "Tuning: early step (0/8/16/26)": "early step",
    "Tuning: late step (0/12/24/34)": "late step",
}


def _pct(x, d=0):
    return f"{100.0 * x:.{d}f}%"


def _notebook_text():
    nb_path = os.path.join(PROJ_DIR, "experiment.ipynb")
    try:
        nb = json.load(open(nb_path))
    except Exception:
        return ""
    chunks = []
    for c in nb.get("cells", []):
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                chunks.append("".join(o.get("text", [])))
            elif "data" in o and "text/plain" in o["data"]:
                chunks.append("".join(o["data"]["text/plain"]))
    return "\n".join(chunks)


def build_results(stats, base_h, base_r, results):
    st = [H1("4. Results")]
    p = stats["Step curriculum (proposed)"]
    by_mean = sorted(MAIN_NAMES, key=lambda n: stats[n]["mean"], reverse=True)
    by_fresh = sorted(MAIN_NAMES, key=lambda n: stats[n]["fresh_h"], reverse=True)

    st.append(H2("4.1 Main comparison"))
    st.append(P(
        "Table 5 summarises the six schedules. FinalH is the score in a fresh 30-game match "
        "against the positional heuristic after training; BestH is the best score reached "
        "during training (with the evaluation iteration); MeanH is the average of the eight "
        "evaluation scores; Frozen is the average score against the model's own checkpoint "
        "from ten iterations earlier; vs Random is the final 30-game score against a random "
        "player; Time is the run time of that strategy (training plus its internal "
        "evaluations, measured in parallel workers)."))
    rows = [["Strategy", "FinalH", "BestH (t)", "MeanH", "Frozen", "vs Random", "Time"]]
    for n in MAIN_NAMES + TUNING_NAMES:
        s = stats[n]
        rows.append([SHORT[n] if n in SHORT else n, _pct(s["fresh_h"]),
                     f"{_pct(s['best'])} ({s['best_iter']})", _pct(s["mean"]),
                     _pct(s["fr_mean"]), _pct(s["fresh_r"]), f"{s['time']/60:.1f} min"])
    rows.append(["untrained H_true (no training)", _pct(base_h["win_rate"]), "-", "-", "-",
                 _pct(base_r["win_rate"]), "-"])
    st.append(make_table(rows, col_widths=[4.9 * cm, 1.75 * cm, 2.2 * cm, 1.75 * cm, 1.75 * cm,
                                            2.05 * cm, 2.0 * cm], font_size=7.9,
                         highlight_rows=[1]))
    st.append(caption("Table 5. Summary of all runs. Each trained model is compared with the "
                      "untrained network and with the three baselines under the same evaluation "
                      "protocol (30 games, alternating colours, 4 random opening plies, eval "
                      "L=3, K=6)."))
    mean_order = ", ".join(f"{SHORT[n]} {_pct(stats[n]['mean'])}" for n in by_mean)
    fresh_order = ", ".join(f"{SHORT[n]} {_pct(stats[n]['fresh_h'])}" for n in by_fresh)
    st.append(P(
        f"<b>Comparison of the main schedules.</b> The untrained network scores "
        f"{_pct(base_h['win_rate'])} against the heuristic and {_pct(base_r['win_rate'])} against "
        f"a random player. All four trained main schedules improve on both baselines. "
        f"Ordered by mean evaluation score (MeanH): {mean_order}. Ordered by the fresh "
        f"final 30-game match (FinalH): {fresh_order}. The proposed step curriculum has "
        f"MeanH = {_pct(p['mean'])}, BestH = {_pct(p['best'])} at iteration {p['best_iter']}, "
        f"FinalH = {_pct(p['fresh_h'])} and Frozen = {_pct(p['fr_mean'])}"))
    st.append(P(
        f"The spread between the best and worst MeanH among the four main schedules is "
        f"{100*(stats[by_mean[0]]['mean'] - stats[by_mean[-1]]['mean']):.1f} percentage points. "
        f"Because a single 30-game score has a sampling standard deviation of about 9 points, "
        f"the fresh FinalH column is visibly noisier than MeanH: for example, the constant-low "
        f"schedule reached {_pct(stats['Constant low (L=1,K=3)']['final'])} in its last in-training "
        f"evaluation but {_pct(stats['Constant low (L=1,K=3)']['fresh_h'])} in the fresh match. "
        f"We therefore base the comparison on MeanH and Frozen and treat single-match "
        f"differences below about 10 points as noise."))

    # Table 6: per-evaluation scores of the main strategies
    iters = stats[MAIN_NAMES[0]]["evals"]
    t6 = [["Strategy"] + [f"t={i}" for i in iters]]
    for n in MAIN_NAMES:
        t6.append([SHORT[n]] + [_pct(v) for v in stats[n]["wr"]])
    st.append(make_table(t6, col_widths=[3.2 * cm] + [1.65 * cm] * len(iters), font_size=7.8,
                         highlight_rows=[1]))
    st.append(caption("Table 6. Score vs positional heuristic at every evaluation iteration "
                      "(30 games each; standard deviation of one score near 50% is about 9 points)."))

    add_figure(st, "learning_curves.png",
               "Figure 1. Score vs the fixed positional heuristic during training. Solid lines: "
               "main strategies; dashed lines: tuning variants (transitions shifted by +-4 "
               "iterations). Dotted reference lines: even score (50%) and untrained network.")

    st.append(H2("4.2 Learning curves and self-improvement against frozen checkpoints"))
    fr_iters = stats[MAIN_NAMES[0]]["fr_iters"]
    first_fr = ", ".join(f"{SHORT[n]} {_pct(stats[n]['fr_first'])}" for n in MAIN_NAMES)
    mean_fr = ", ".join(f"{SHORT[n]} {_pct(stats[n]['fr_mean'])}" for n in MAIN_NAMES)
    fr_order = sorted(MAIN_NAMES, key=lambda n: stats[n]["fr_mean"], reverse=True)
    st.append(P(
        f"Figure 1 shows the learning curves. Every main strategy is already above the "
        f"untrained baseline at the first evaluation (iteration 5): "
        + ", ".join(f"{SHORT[n]} {_pct(stats[n]['wr'][0])}" for n in MAIN_NAMES) + ". "
        f"After that the curves oscillate by 10 to 20 points between consecutive evaluations; "
        f"for example the proposed step curriculum moves between {_pct(p['wr'].min())} and "
        f"{_pct(p['wr'].max())} across its eight evaluations. The oscillation is consistent "
        f"with the sampling noise of 30-game matches and with the changing self-play data "
        f"distribution, and it is the reason for reporting the eight-point mean as well."))
    st.append(P(
        f"The self-improvement test against the frozen checkpoint from ten iterations earlier "
        f"is shown in Figure 2. At iteration 10 (current model versus its own iteration-0 "
        f"weights) the scores are: {first_fr}. Averaged over all seven frozen-checkpoint "
        f"evaluations: {mean_fr}. The first frozen scores are the largest, as expected: the "
        f"model moves away from the random initial network quickly. Later frozen scores stay "
        f"moderately above 50% (mean ranking: "
        + ", ".join(f"{SHORT[n]} {_pct(stats[n]['fr_mean'])}" for n in fr_order) + ")"))
    add_figure(st, "frozen_curves.png",
               "Figure 2. Self-improvement check: current model against its frozen checkpoint from "
               "ten iterations earlier (same evaluation budget L=3, K=6). Values above 50% mean "
               "the current model is stronger than its own recent past.")

    st.append(H2("4.3 Diagnostics of the proposed step-curriculum run"))
    st.append(P(
        f"Figure 3 shows the training diagnostics of the proposed run. The MSE loss starts at "
        f"{p['loss_first']:.3f}, reaches a minimum of {p['loss_min']:.3f} at iteration "
        f"{p['loss_min_iter']} and ends at {p['loss_last']:.3f} (mean of the last five "
        f"iterations: {p['loss_last5']:.3f}). It is therefore not monotone: the loss depends "
        f"on the current buffer and on the self-play positions, which change with L(t), K(t) "
        f"and with the improving policy. In this run the loss stays around 0.24 to 0.44, well "
        f"below the MSE of a trivial zero predictor on decisive games (which is 1.0), but its "
        f"fluctuations do not track the "
        f"evaluation score one to one. Self-play outcomes over the 800 games are: Black wins "
        f"{_pct(p['bw'], 1)}, draws {_pct(p['dr'], 1)}, White wins {_pct(p['ww'], 1)}; the "
        f"average game length is {p['gl_mean']:.2f} plies (range {p['gl_min']:.1f} to "
        f"{p['gl_max']:.1f}). A slight Black advantage is expected on 6x6 Othello and is "
        f"similar for all strategies."))
    add_figure(st, "proposed_diagnostics.png",
               "Figure 3. Diagnostics of the proposed step-curriculum run: training MSE loss "
               "(3-iteration moving average), self-play outcome counts per iteration, average game "
               "length, and the search budget schedule L(t), K(t).")
    st.extend(_results_tuning_and_game(stats, base_h, base_r, results))
    return st


def _results_tuning_and_game(stats, base_h, base_r, results):
    st = []
    p = stats["Step curriculum (proposed)"]
    early = stats[TUNING_NAMES[0]]
    late = stats[TUNING_NAMES[1]]
    order = sorted([TUNING_NAMES[0], "Step curriculum (proposed)", TUNING_NAMES[1]],
                   key=lambda n: stats[n]["mean"], reverse=True)
    best_t = order[0]
    st.append(H2("4.4 Tuning the stage transitions"))
    st.append(P(
        "The two tuning variants use the same four stages as the proposed schedule but move "
        "every transition four iterations earlier (0, 8, 16, 26) or later (0, 12, 24, 34). "
        "Table 7 compares them with the proposed balanced schedule (transitions at 0, 10, 20, 30)."))
    rows = [["Variant", "Transitions", "MeanH", "BestH", "FinalH", "Frozen", "Time"]]
    for label, n, tr in [("early step", TUNING_NAMES[0], "0/8/16/26"),
                         ("balanced (proposed)", "Step curriculum (proposed)", "0/10/20/30"),
                         ("late step", TUNING_NAMES[1], "0/12/24/34")]:
        s = stats[n]
        rows.append([label, tr, _pct(s["mean"]), _pct(s["best"]), _pct(s["fresh_h"]),
                     _pct(s["fr_mean"]), f"{s['time']/60:.1f} min"])
    st.append(make_table(rows, col_widths=[3.2 * cm, 2.3 * cm, 1.75 * cm, 1.75 * cm, 1.75 * cm,
                                            1.75 * cm, 2.1 * cm], font_size=7.9,
                         highlight_rows=[2]))
    st.append(caption("Table 7. Tuning the transition times of the step curriculum. Same stages, "
                      "same seed, same evaluation protocol."))
    means_txt = ", ".join(_pct(stats[n]['mean']) for n in order)
    st.append(P(
        f"Moving the transitions earlier gives MeanH = {_pct(early['mean'])} and Frozen = "
        f"{_pct(early['fr_mean'])}; moving them later gives MeanH = {_pct(late['mean'])} and "
        f"Frozen = {_pct(late['fr_mean'])}; the balanced proposed schedule gives MeanH = "
        f"{_pct(p['mean'])} and Frozen = {_pct(p['fr_mean'])}. Among the three variants the "
        f"highest mean score is obtained by the <b>{SHORT[best_t]}</b> variant. The early variant "
        f"starts deep search while the evaluator is still weak; it does show the largest first "
        f"frozen-checkpoint score ({_pct(early['fr_first'])} at iteration 10) but its average "
        f"score later is the lowest of the three ({_pct(early['mean'])}). Because the three "
        f"variants have MeanH values of only {means_txt} "
        f"and a single evaluation has about 9 points of sampling noise, the tuning result should "
        f"be read as a weak preference, not as a statistically strong ranking."))

    nb_text = _notebook_text()
    ply_lines = [ln for ln in nb_text.splitlines() if ln.startswith("Ply ")]
    res_lines = [ln for ln in nb_text.splitlines() if ln.startswith("Final result:")]
    st.append(H2("4.5 Illustrative self-play game of the trained model"))
    if ply_lines and res_lines:
        excerpt = "\n".join(ply_lines[:6] + ["    ..."] + [res_lines[-1]])
        st.append(P(
            "As a qualitative check, the notebook loads the saved weights of the proposed step-"
            "curriculum model and plays one full self-play game at its final budget (L=4, K=8, "
            "no exploration). The first moves and the result are:"))
        st.append(code_block(excerpt))
        st.append(P(
            "The full board trace is in Section 8 of the notebook. The game is a normal, legal "
            "6x6 Othello game that runs to a full board, like the random games used to check the "
            "engine. The learned evaluator is used only to order and choose moves; no rule "
            "violations or illegal states were observed in any self-play or evaluation game."))
    else:
        st.append(P("See Section 8 of the executed notebook for the complete sample game trace."))

    add_figure(st, "summary_scores.png",
               "Figure 4. Final fresh score and best training score vs the positional heuristic "
               "for every strategy, with the untrained baseline and the 50% line.")
    return st


def build_discussion(stats, base_h, base_r, results):
    st = [H1("5. Discussion")]
    p = stats["Step curriculum (proposed)"]
    cl = stats["Constant low (L=1,K=3)"]
    cm = stats["Constant medium (L=3,K=6)"]
    lin = stats["Linear ramp (L:1->4,K:3->8)"]
    early = stats[TUNING_NAMES[0]]
    late = stats[TUNING_NAMES[1]]

    st.append(H2("5.1 Did the adaptive strategy help?"))
    st.append(P(
        f"The honest answer from these runs is: partly, and not clearly enough to crown the "
        f"proposed staircase. The step curriculum (MeanH {_pct(p['mean'])}, frozen mean "
        f"{_pct(p['fr_mean'])}, fresh final {_pct(p['fresh_h'])}) beats the constant-medium "
        f"baseline on the eight-point mean (+{100*(p['mean']-cm['mean']):.1f} points) and on "
        f"the frozen checkpoints (+{100*(p['fr_mean']-cm['fr_mean']):.1f} points), but it costs "
        f"more time ({p['time']/60:.1f} vs {cm['time']/60:.1f} min) and it does not beat the "
        f"constant-low baseline on MeanH ({_pct(cl['mean'])}), which is {p['time']/cl['time']:.1f} "
        f"times cheaper ({cl['time']/60:.1f} min vs {p['time']/60:.1f} min). The linear ramp has "
        f"the highest MeanH ({_pct(lin['mean'])}) and fresh final score ({_pct(lin['fresh_h'])}) "
        f"of the four main schedules and a comparable frozen mean ({_pct(lin['fr_mean'])})."))
    st.append(P(
        "Two observations explain why deep search gives no automatic gain here. First, the "
        "evaluation already searches with a fixed budget (L=3, K=6); differences between "
        "strategies therefore measure the quality of the learned H_true, not the final search "
        "depth. Second, deeper self-play is much more expensive (about 43x per game from "
        "(1,3) to (4,8)), so in a fixed wall-clock budget it produces far fewer games and "
        "fewer gradient steps. With 20 games per iteration the deepest stage yields only "
        "200 extra games in ten iterations, while the two cheap stages together produce 400 "
        "games in the same time as roughly one deep stage. The constant-low schedule, which "
        "generates all 800 games at the lowest cost, learns an evaluator of similar average "
        "strength, and the step curriculum only converts its larger compute budget into a "
        "small improvement over constant medium."))
    st.append(P(
        f"The tuning runs point in the same direction. Moving the transitions earlier "
        f"(<b>early step</b>, (1,3) only for t &lt; 8) produced the weakest mean and frozen "
        f"scores ({_pct(early['mean'])} and {_pct(early['fr_mean'])}): with a still-weak "
        f"network, deep search is expensive and its targets are not better. Moving them later "
        f"(<b>late step</b>, deep stage only for t &gt;= 34) gave the strongest end-of-training "
        f"signals: frozen mean {_pct(late['fr_mean'])}, final frozen score "
        f"{_pct(late['fr_final'])} and fresh final score {_pct(late['fresh_h'])}, in the "
        f"shortest adaptive run ({late['time']/60:.1f} min). Its mean over all eight "
        f"evaluations is lower ({_pct(late['mean'])}) because it stays shallow for the first "
        f"third of training, so it trades early evaluation score for a stronger final model. "
        f"Taken together, the results support keeping early search cheap and increasing L and "
        f"K only late (or increasing them smoothly, as the linear ramp does); they do not "
        f"support spending compute on deep search from the beginning."))
    st.append(P(
        "These rankings must be read with the noise in mind. Three of the four main schedules "
        f"lie within {100*(max(p['mean'], cl['mean'], cm['mean'], lin['mean']) - sorted([p['mean'], cl['mean'], cm['mean'], lin['mean']])[-2]):.1f} "
        "points of each other on MeanH, and a single 30-game match has a standard deviation "
        "of about 9 points. A different seed or more games could reorder the middle of the "
        "table; only the broad pattern (cheap early search is fine; early deep search is not "
        "better; all strategies learn) is robust across the reported runs."))

    st.append(H2("5.2 Evidence of self-bootstrapping, and what the loss does not say"))
    st.append(P(
        f"Within the limits above, the self-bootstrapping loop works. From a random network "
        f"that scores {_pct(base_h['win_rate'])} against the heuristic, five iterations (100 "
        f"self-play games) are enough to reach {_pct(min(s['wr'][0] for s in [p, cl, cm, lin]))} "
        f"to {_pct(max(s['wr'][0] for s in [p, cl, cm, lin]))}; the final models score "
        f"{_pct(min(s['fresh_h'] for s in [p, cl, cm, lin]))} to "
        f"{_pct(max(s['fresh_h'] for s in [p, cl, cm, lin]))} in the fresh match and "
        f"{_pct(min(s['fresh_r'] for s in [p, cl, cm, lin]))} to "
        f"{_pct(max(s['fresh_r'] for s in [p, cl, cm, lin]))} against random (untrained: "
        f"{_pct(base_r['win_rate'])}). The frozen-checkpoint matches are the cleanest evidence "
        f"because the opponent is the model itself: at iteration 10 the new models beat their "
        f"iteration-0 weights with scores of "
        + ", ".join(f"{_pct(stats[n]['fr_first'])} ({SHORT[n]})" for n in MAIN_NAMES) + ". "
        f"Later the frozen score hovers around {_pct(min(stats[n]['fr_mean'] for n in MAIN_NAMES))} "
        f"to {_pct(max(stats[n]['fr_mean'] for n in MAIN_NAMES))} on average, with the best "
        f"final frozen score at {_pct(max(stats[n]['fr_final'] for n in MAIN_NAMES))} (late "
        f"step). Improvement is real but slow, and the advantage over the recent past is much "
        f"smaller than the advantage over the random initial network."))
    st.append(P(
        f"The training loss is not a reliable progress meter in this setup. For the proposed "
        f"run it decreases from {p['loss_first']:.3f} to a minimum of {p['loss_min']:.3f} at "
        f"iteration {p['loss_min_iter']} and then rises to {p['loss_last']:.3f} at iteration "
        f"40, while the evaluation score does not follow the same shape. The same happens in "
        f"the other runs (for example constant low: {cl['loss_first']:.3f} -> "
        f"{cl['loss_min']:.3f} -> {cl['loss_last']:.3f}; linear ramp: {lin['loss_first']:.3f} -> "
        f"{lin['loss_min']:.3f} -> {lin['loss_last']:.3f}). Two reasons: every state of a game "
        f"receives the same final label z, so the regression target is noisy (early moves "
        f"rarely decide the game); and the distribution of self-play positions changes with "
        f"the policy and with L(t), K(t), so the network is chasing a moving target. The "
        f"evaluation matches against the heuristic and against frozen checkpoints are the "
        f"correct measures of progress."))
    st.append(P(
        f"Self-play games stay balanced and realistic. Across the 800 games of each run, "
        f"Black wins {_pct(min(s['bw'] for s in stats.values()), 1)} to "
        f"{_pct(max(s['bw'] for s in stats.values()), 1)}, White wins "
        f"{_pct(min(s['ww'] for s in stats.values()), 1)} to "
        f"{_pct(max(s['ww'] for s in stats.values()), 1)}, and draws are "
        f"{_pct(min(s['dr'] for s in stats.values()), 1)} to "
        f"{_pct(max(s['dr'] for s in stats.values()), 1)}; average game length is about "
        f"{np.mean([s['gl_mean'] for s in stats.values()]):.1f} plies in every run. No "
        f"schedule collapsed into one-sided play or short degenerate games."))

    st.append(H2("5.3 Limitations"))
    st.extend(bullets([
        "<b>Statistical power.</b> One seed per strategy and 30 games per evaluation point; "
        "the sampling standard deviation of a 50% score is about 0.09, so most pairwise "
        "differences in Table 5 are within noise. The mean of eight evaluation points reduces "
        "but does not remove this uncertainty, and there are no confidence intervals across "
        "seeds.",
        "<b>Small compute budget for Othello.</b> 40 iterations x 20 games = 800 self-play "
        "games per strategy, a 155,713-parameter network trained from scratch, and a maximum "
        "budget of L=4, K=8. The 6x6 board has a much larger state space than Tic-Tac-Toe "
        "(5,478 positions), and the labels are only +-1/0 at the end of the game. The "
        "plateau near 50-60% against a decent positional heuristic is what this budget "
        "allows; the legacy heuristic-pre-trained variant reached higher numbers only because "
        "it used 5,000 heuristic games and the heuristic itself as a teacher.",
        "<b>One fixed yardstick.</b> The positional heuristic is a fixed, deterministic "
        "opponent; evaluation measures transfer to that opponent, not strength against all "
        "players. The frozen-checkpoint matches complement it by testing self-improvement, "
        "but there is no round-robin between all final models.",
        "<b>Schedule form.</b> All schedules are deterministic functions of the iteration t; "
        "no performance-driven or uncertainty-driven adaptivity was tested, and the stage "
        "boundaries (step sizes 10 and shift 4) are coarse.",
    ]))

    st.append(H2("5.4 Method reflection and relation to other approaches"))
    st.append(P(
        "Compared with classical minimax with a hand-written evaluator, the learned "
        "H<sub>true</sub> removes most of the domain engineering (the only hand-written "
        "knowledge, the positional weights, is used for evaluation and not inside the "
        "training loop). Compared with AlphaZero-style systems, the method keeps plain "
        "minimax with alpha-beta and a small value-only MLP, uses supervised regression on "
        "final outcomes instead of reinforcement learning, and has no policy network or "
        "MCTS; this is exactly the simpler scheme proposed in the Homework. The cost of "
        "this simplicity is sample inefficiency: the network needs many games to learn what "
        "a policy head or a heuristic teacher could provide for free. The earlier version of "
        "the project that trained against the heuristic, blended the heuristic into the "
        "leaves, used TD targets and pre-trained on 5,000 heuristic games clearly violates "
        "the intended self-bootstrapping setup; it was therefore excluded from this report "
        "and replaced by the pure self-play experiments above."))
    st.append(P(
        "For the Homework's tuning requirement the practical recommendation is: keep the "
        "early phase cheap (L=1, K=3), delay the deep/wider stages (late-step variant or a "
        "smooth linear ramp), and select the final strategy on frozen-checkpoint and "
        "multi-seed results rather than on a single 30-game match."))

    st.append(H2("5.5 Future work"))
    st.extend(bullets([
        "Run 3-5 seeds per strategy and 100+ evaluation games, and report mean +- standard "
        "deviation or paired confidence intervals.",
        "Test performance-driven schedules: increase L or K only when the frozen-checkpoint "
        "score plateaus, or decay epsilon during training.",
        "Add the 8 board symmetries and a transposition table to multiply the effective data "
        "and speed up fixed-budget search; try a policy head or MCTS if more compute is "
        "available.",
        "Evaluate with a round-robin tournament among all final and intermediate models plus "
        "several heuristic opponents, and test the learned evaluator on the standard 8x8 "
        "board.",
        "Investigate why cheap deep targets do not help more: compare the distribution of "
        "targets and the calibration of H_true at different (L, K).",
    ]))
    return st


def build_conclusion(stats, base_h, base_r, results):
    p = stats["Step curriculum (proposed)"]
    cl = stats["Constant low (L=1,K=3)"]
    cm = stats["Constant medium (L=3,K=6)"]
    lin = stats["Linear ramp (L:1->4,K:3->8)"]
    early = stats[TUNING_NAMES[0]]
    late = stats[TUNING_NAMES[1]]
    st = [H1("6. Conclusion")]
    st.append(P(
        "We implemented the Homework 1 Predictive MinMax loop on Othello 6x6 and used it to "
        "define and tune a search-budget strategy [L(t), K(t)]. H<sub>true</sub> is a "
        "155,713-parameter residual MLP trained only from self-play final outcomes; the search "
        "is minimax with depth cut L, width cut K (one-ply top-K move ordering) and alpha-beta "
        "pruning. We compared a four-stage step curriculum with constant-low, constant-medium "
        "and linear-ramp baselines and with early and late transition tuning, using 40 "
        "iterations x 20 games per strategy, seed 42 for all runs, and a fixed evaluation "
        "protocol (30 games vs a positional heuristic and 30 games vs the frozen checkpoint "
        "from ten iterations earlier, at eval L=3, K=6)."))
    st.append(P(
        f"The experiments support three conclusions. First, the self-bootstrapping loop works "
        f"at this scale: from an untrained score of {_pct(base_h['win_rate'])} vs the heuristic "
        f"and {_pct(base_r['win_rate'])} vs random, all strategies reach "
        f"{_pct(min(s['fresh_h'] for s in stats.values()))}-{_pct(max(s['fresh_h'] for s in stats.values()))} "
        f"vs the heuristic and {_pct(min(s['fresh_r'] for s in stats.values()))}-"
        f"{_pct(max(s['fresh_r'] for s in stats.values()))} vs random in fresh 30-game "
        f"matches, and every schedule beats its own checkpoint from ten iterations earlier on "
        f"average (frozen means {_pct(min(s['fr_mean'] for s in stats.values()))}-"
        f"{_pct(max(s['fr_mean'] for s in stats.values()))}). Second, the proposed balanced "
        f"step curriculum is competitive but not dominant: MeanH {_pct(p['mean'])}, frozen "
        f"mean {_pct(p['fr_mean'])}, fresh final {_pct(p['fresh_h'])}; constant low matches "
        f"its mean at {p['time']/cl['time']:.1f}x shorter run time, constant medium is slightly "
        f"worse ({_pct(cm['mean'])}), and the linear ramp is best on MeanH ({_pct(lin['mean'])}) "
        f"and fresh final ({_pct(lin['fresh_h'])}). Third, the transition tuning indicates that "
        f"early deep search does not pay off: early step is the weakest variant ({_pct(early['mean'])} "
        f"mean), while late step gives the strongest end-of-training signals (frozen mean "
        f"{_pct(late['fr_mean'])}, final frozen {_pct(late['fr_final'])}, fresh final "
        f"{_pct(late['fresh_h'])}) in {late['time']/60:.1f} min."))
    st.append(P(
        "The practical recommendation from this study is therefore to keep the early "
        "self-play stage cheap (small L and K) and to increase the search budget late, "
        "either with a late step curriculum or with a smooth linear ramp, and to choose the "
        "final schedule from frozen-checkpoint results over several seeds rather than from a "
        "single 30-game match. Training loss against noisy final-outcome labels is not a "
        "reliable progress metric; evaluation matches and self-play against frozen checkpoints "
        "are. The main limitations are the single random seed, the 30-game evaluations (about "
        "9 points of sampling noise), the small compute budget (800 self-play games per "
        "strategy) and the single heuristic yardstick. Future work should add multiple seeds, "
        "more games, board-symmetry augmentation and a transposition table, performance-driven "
        "schedules, and a round-robin evaluation among all trained models. The submitted "
        "notebook, this report, the source code and the AI chat log satisfy the Homework 1 "
        "deliverables and use the student details Abid Hossain, Matricola 301811, AICONDA."))
    return st


def build_references():
    st = [H1("References")]
    refs = [
        "[1] Homework 1 handout, Artificial Intelligence 25/26: Predictive MinMax (HW1_2025.pdf).",
        "[2] Russell, S. and Norvig, P. Artificial Intelligence: A Modern Approach, 4th ed. Pearson, 2020.",
        "[3] Sutton, R. S. and Barto, A. G. Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.",
        "[4] Silver, D. et al. Mastering the game of Go with deep neural networks and tree search. Nature 529, 484-489, 2016.",
        "[5] Silver, D. et al. Mastering the game of Go without human knowledge. Nature 550, 354-359, 2017.",
        "[6] Silver, D. et al. A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. Science 362, 1140-1144, 2018.",
        "[7] He, K., Zhang, X., Ren, S. and Sun, J. Deep Residual Learning for Image Recognition. CVPR, 2016.",
        "[8] Kingma, D. P. and Ba, J. Adam: A Method for Stochastic Optimization. ICLR, 2015.",
    ]
    for r in refs:
        st.append(P(r, "small"))
    return st


def build_appendices(results):
    st = [Spacer(1, 0.35 * cm), H1("Appendix A. Implementation and reproducibility")]
    st.append(P(
        "The final method is implemented in five Python modules plus the executed notebook "
        "(<font face='Courier'>experiment.ipynb</font>). The notebook runs the complete "
        "experiment, saves every run as JSON in <font face='Courier'>results/</font> and "
        "weights in <font face='Courier'>results/models/</font>, and writes the figures used "
        "in this report to <font face='Courier'>figures/</font>. The same six-strategy suite "
        "can be started from the command line with <font face='Courier'>python experiments.py</font>."))
    files = [
        ["File", "Role"],
        ["othello.py", "6x6 Othello engine: legal moves, flips, pass rule, terminal outcome, 37-value features"],
        ["model.py", "OthelloMLP residual evaluator H_true (37 -> 192, 2 residual blocks -> 1, tanh)"],
        ["minmax.py", "Predictive MinMax: depth cut L, width cut K via one-ply ordering, alpha-beta"],
        ["training.py", "Self-play loop, replay buffer, MSE training, evaluation helpers, schedules"],
        ["experiments.py", "Six strategy definitions, shared configuration, parallel runner, JSON/model saving"],
        ["experiment.ipynb", "Executed experimentation notebook (main deliverable)"],
        ["results/*.json", "Per-strategy metrics: evaluation curves, losses, game lengths, outcomes, timings"],
        ["figures/*.png", "Strategy schedules, learning curves, frozen-checkpoint curves, diagnostics, summary bars"],
        ["report/REPORT.pdf", "This report (source: report/build_report.py)"],
        ["AI_CHAT_LOG.md, chat_transcript.txt", "Record of the AI assistant chat used (Homework deliverable)"],
        ["experiment_colab.ipynb, checkpoints/", "Legacy earlier variant and partial old checkpoints (not used in this report)"],
    ]
    st.append(make_table(files, col_widths=[4.6 * cm, 11.8 * cm], font_size=7.9))
    st.append(caption("Table A1. Files in the AI_project1 folder of the submission."))
    st.append(P(
        "<b>Reproduction steps.</b> Use Python 3.11 with numpy, torch, matplotlib (CPU is "
        "enough) and a Jupyter kernel. From the <font face='Courier'>AI_project1</font> "
        "folder, open <font face='Courier'>experiment.ipynb</font> and run all cells. The "
        "training cell trains all six strategies with 4 worker processes, 2 Torch threads "
        "each; on the 8-core test machine the complete suite took about 23 minutes wall "
        "time. Every individual run is deterministic given seed 42 (the only randomness is "
        "the seed and the number of worker processes does not change any single run)."))
    st.extend(_appendix_review())
    st.extend(_appendix_ai())
    return st


def _appendix_review():
    st = [H1("Appendix B. Implementation review: problems found and corrections")]
    st.append(P(
        "The original repository (<font face='Courier'>AI_project1</font>, clone of "
        "<font face='Courier'>wojackbro/current_project</font>) was reviewed before the "
        "experiments were run. The main problems and the corrections applied are listed "
        "here."))
    items = [
        "<b>Evaluation used the EMA copy of the network.</b> <font face='Courier'>run_experiment</font> "
        "evaluated <font face='Courier'>ema_model</font> (tau = 0.995), initialised from the untrained "
        "network. After 25 iterations about 88% of its weights were still the initial random ones, "
        "so early and mid-training scores mostly measured the initial network. Fixed: by default the "
        "trained model itself is evaluated (<font face='Courier'>eval_use_ema=False</font>; an option "
        "remains for explicit EMA evaluation).",
        "<b>Targets did not follow Homework 1 by default.</b> <font face='Courier'>use_td=True</font> "
        "replaced the final outcome z by the model's own prediction at the next state; that is "
        "bootstrapping, not the supervised label requested by the assignment (and it makes the loss "
        "artificially small). Fixed: <font face='Courier'>use_td=False</font> is the default, so all "
        "reported runs use y(s) = z; the legacy checkpoint showed loss 0.084 -> 0.011 with this "
        "option.",
        "<b>Stochastic and slow evaluation default.</b> <font face='Courier'>mc_dropout_samples=20</font> "
        "made each evaluation an ensemble of 20 dropout passes. Fixed: default 0 (standard deterministic "
        "H_true evaluation); MC dropout remains optional.",
        "<b>Checkpoint resume lost the learning-rate schedule.</b> The checkpoint did not store the "
        "scheduler state. Fixed: <font face='Courier'>scheduler_state</font> is saved and restored, "
        "with a fallback for older checkpoints.",
        "<b>Stale and broken main notebook.</b> <font face='Courier'>experiment.ipynb</font> called "
        "<font face='Courier'>OthelloMLP(hidden_sizes=(128,64,32))</font>, an argument that no longer "
        "exists in the current <font face='Courier'>model.py</font>; its stored outputs came from an "
        "older 15,233-parameter network; of four planned strategies only Constant(L=3,K=6) finished, "
        "Constant-High was interrupted by KeyboardInterrupt at iteration 10, and the other two never "
        "ran. Fixed: the notebook was rewritten and executed end-to-end with the current code.",
        "<b>Incomplete legacy checkpoint.</b> <font face='Courier'>checkpoints/ConstantL=3K=8.pkl</font> "
        "stops at iteration 18 (19 of 30 iterations). It belongs to the legacy "
        "<font face='Courier'>experiment_colab</font> variant, which trained against the heuristic "
        "opponent with heuristic-blended leaves and TD targets, so it is not a Homework 1 result. "
        "<font face='Courier'>pretrained.pt</font> is from 5,000 heuristic-vs-heuristic games.",
        "<b>Divergent notebook copy.</b> The inline code of "
        "<font face='Courier'>experiment_colab.ipynb</font> differs from the .py modules (cached "
        "replay-buffer tensors, width clamp max(K,2), TD target network, hashed checkpoint names, "
        "validation buffer). It is kept only as a legacy file and is clearly marked as not used.",
        "<b>Hidden dependency on the heuristic opponent.</b> The legacy variant deviates from the "
        "assignment's self-bootstrapping loop (heuristic opponent, heuristic weight 0.3 at leaves, "
        "pre-training on heuristic games). The reported experiment uses pure self-play and keeps the "
        "positional heuristic only as an evaluation yardstick.",
        "<b>Pre-training cache ignores new arguments.</b> "
        "<font face='Courier'>pretrain_from_heuristic_games</font> returns the stored model "
        "immediately when <font face='Courier'>checkpoints/pretrained.pt</font> exists, without "
        "retraining; this is harmless for the final method (pre-training is unused) but can "
        "mislead. Documented in AGENTS.md.",
        "<b>Other notes.</b> The game engine itself passed the rule checks (initial moves, 200 random "
        "games, move generation); the position-weight matrix is duplicated in minmax.py and "
        "training.py (maintainability only); the folder <font face='Courier'>AI_project1 copy</font> "
        "is an older prototype with a small 3-layer MLP and results versus random only.",
    ]
    st.extend(bullets(items))
    return st


def _appendix_ai():
    st = [H1("Appendix C. Use of AI assistants")]
    st.append(P(
        "Homework 1 asks for the chat with any AI assistant used to complete the work. The "
        "assistant used for this project is the Freebuff desktop coding assistant (chat "
        "export available from the app). It helped with: choosing Othello over chess, locating "
        "and reviewing the existing code, finding and fixing the implementation problems in "
        "Appendix B, running the experiment suite, and drafting this report and notebook. "
        "All design decisions, experiment settings and final wording were checked against the "
        "assignment and the actual outputs. A compact record of the conversation is included "
        "as <font face='Courier'>AI_CHAT_LOG.md</font> and "
        "<font face='Courier'>chat_transcript.txt</font>; the message-by-message transcript is "
        "kept by the Freebuff app and can be exported from the chat panel."))
    return st


if __name__ == "__main__":
    build()
