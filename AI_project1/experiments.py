"""
Experiment suite for Predictive MinMax on Othello 6x6.

Each strategy [L(t), K(t)] is trained with the exact Homework 1 loop:
pure self-play with H_true, Monte-Carlo targets equal to the final outcome z,
and supervised MSE training on the visited states.

Usage (from a script):
    python experiments.py            # runs the full suite in parallel
    python experiments.py --smoke    # tiny smoke test
"""

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from training import (
    constant_strategy,
    linear_strategy,
    play_against_heuristic,
    play_against_random,
    run_experiment,
    step_strategy,
)

SEED = 42
N_ITERATIONS = 40
EVAL_GAMES = 30
OPENING_RANDOM_PLIES = 4

# Fixed evaluation budget used for every strategy (so numbers are comparable).
EVAL_L = 3
EVAL_K = 6

# ── strategy definitions ────────────────────────────────────────────

# Default configuration: textbook Predictive MinMax (no heuristic opponent,
# no TD targets, no heuristic blend, no pretraining).
DEFAULT_CFG = dict(
    n_iterations=N_ITERATIONS,
    games_per_iter=20,
    eval_every=5,
    eval_games=EVAL_GAMES,
    eval_L=EVAL_L,
    eval_K=EVAL_K,
    eval_opening_random_plies=OPENING_RANDOM_PLIES,
    board_size=6,
    epsilon=0.1,           # exploratory random move probability during self-play
    lr=1e-3,
    lr_min=1e-5,
    buffer_size=10_000,
    train_epochs=10,
    batch_size=64,
    frozen_eval_lag=10,
    frozen_eval_games=EVAL_GAMES,
    train_with_heuristic=False,
    eval_vs_heuristic=True,
    n_heuristic_buffer_games=0,
    heuristic_weight=0.0,
    use_td=False,
    ema_tau=0.995,
    weight_decay=1e-4,
    clip_grad_norm=1.0,
    mc_dropout_samples=0,
    checkpoint_dir=None,
    verbose=False,
    seed=SEED,
    eval_use_ema=False,
)

# 40-iteration step schedule: each row is (first iteration, L, K).
PROPOSED_STEPS = [(0, 1, 3), (10, 2, 4), (20, 3, 6), (30, 4, 8)]

STRATEGIES = {
    "Step curriculum (proposed)": {
        "kind": "step", "steps": PROPOSED_STEPS,
        "group": "main",
        "description": "L,K grow in four stages: (1,3) -> (2,4) -> (3,6) -> (4,8).",
    },
    "Constant low (L=1,K=3)": {
        "kind": "constant", "params": (1, 3),
        "group": "main",
        "description": "Shallow, narrow search for all iterations.",
    },
    "Constant medium (L=3,K=6)": {
        "kind": "constant", "params": (3, 6),
        "group": "main",
        "description": "Moderate search for all iterations.",
    },
    "Linear ramp (L:1->4,K:3->8)": {
        "kind": "linear", "params": (1, 4, 3, 8, N_ITERATIONS),
        "group": "main",
        "description": "Smooth linear increase of L and K over training.",
    },
    "Tuning: early step (0/8/16/26)": {
        "kind": "step", "steps": [(0, 1, 3), (8, 2, 4), (16, 3, 6), (26, 4, 8)],
        "group": "tuning",
        "description": "Same stages as proposed, transitions 4 iterations earlier.",
    },
    "Tuning: late step (0/12/24/34)": {
        "kind": "step", "steps": [(0, 1, 3), (12, 2, 4), (24, 3, 6), (34, 4, 8)],
        "group": "tuning",
        "description": "Same stages as proposed, transitions 4 iterations later.",
    },
}


def make_strategy(name: str):
    """Build the strategy function for a named entry of STRATEGIES."""
    spec = STRATEGIES[name]
    if spec["kind"] == "step":
        fn = step_strategy(spec["steps"])
    elif spec["kind"] == "constant":
        fn = constant_strategy(*spec["params"])
    elif spec["kind"] == "linear":
        fn = linear_strategy(*spec["params"])
    else:
        raise ValueError(f"unknown strategy kind: {spec['kind']}")
    fn.__name__ = name
    return fn


# ── helpers ─────────────────────────────────────────────────────────

def slugify(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def to_jsonable(obj):
    """Convert numpy scalars / arrays to plain Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def timeout_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


# ── single run ──────────────────────────────────────────────────────

def run_one(name: str, cfg_overrides: dict | None = None, out_dir: str = "results",
            n_threads: int = 2) -> dict:
    """Train one strategy, evaluate the final model, save metrics + weights."""
    torch.set_num_threads(n_threads)  # keep parallel workers from oversubscribing

    cfg = dict(DEFAULT_CFG)
    if cfg_overrides:
        cfg.update(cfg_overrides)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)

    strategy_fn = make_strategy(name)
    t0 = time.time()
    model, metrics = run_experiment(strategy_fn, **cfg)
    elapsed = time.time() - t0

    # Extra end-of-training evaluations with the final model H_true.
    final_heuristic = play_against_heuristic(
        model, EVAL_L, EVAL_K, n_games=EVAL_GAMES, board_size=6,
        opening_random_plies=OPENING_RANDOM_PLIES,
    )
    final_random = play_against_random(
        model, EVAL_L, EVAL_K, n_games=EVAL_GAMES, board_size=6,
        opening_random_plies=OPENING_RANDOM_PLIES,
    )

    result = {
        "name": name,
        "description": STRATEGIES[name]["description"],
        "group": STRATEGIES[name]["group"],
        "time_seconds": elapsed,
        "config": {k: v for k, v in cfg.items() if k != "verbose"},
        "metrics": metrics,
        "final_vs_heuristic": final_heuristic,
        "final_vs_random": final_random,
    }
    result = to_jsonable(result)

    slug = slugify(name)
    with open(os.path.join(out_dir, f"{slug}.json"), "w") as f:
        json.dump(result, f, indent=2, default=timeout_default)
    torch.save(model.state_dict(), os.path.join(out_dir, "models", f"{slug}.pt"))
    return result


def _worker(payload):
    name, cfg_overrides, out_dir, n_threads = payload
    try:
        res = run_one(name, cfg_overrides, out_dir, n_threads)
        return {"ok": True, "name": name, "summary": {
            "time_seconds": res["time_seconds"],
            "final_heuristic_score": res["final_vs_heuristic"]["win_rate"],
            "final_random_score": res["final_vs_random"]["win_rate"],
        }}
    except Exception as exc:  # report failures instead of hanging the pool
        import traceback
        return {"ok": False, "name": name, "error": f"{exc!r}", "trace": traceback.format_exc()}


def run_suite(names, cfg_overrides=None, out_dir="results", max_workers=4, n_threads=2):
    """Run several strategies in parallel processes; returns summaries."""
    payloads = [(n, cfg_overrides, out_dir, n_threads) for n in names]
    results = []
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = {pool.submit(_worker, p): p[0] for p in payloads}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if res["ok"]:
                s = res["summary"]
                print(f"[done] {res['name']}: {s['time_seconds']:.0f}s, "
                      f"vs heuristic {s['final_heuristic_score']:.0%}", flush=True)
            else:
                print(f"[FAILED] {res['name']}: {res['error']}\n{res['trace']}", flush=True)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny 2-iteration test")
    parser.add_argument("--only", nargs="*", default=None, help="strategy names to run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    if args.smoke:
        smoke_cfg = dict(n_iterations=2, games_per_iter=4, eval_every=1,
                         eval_games=6, frozen_eval_lag=1, frozen_eval_games=6,
                         train_epochs=2, buffer_size=500)
        names = args.only or list(STRATEGIES)[:2]
        out = run_suite(names, smoke_cfg, args.output + "/smoke", max_workers=2, n_threads=1)
    else:
        names = args.only or list(STRATEGIES)
        out = run_suite(names, None, args.output, max_workers=args.workers, n_threads=2)
    print("all ok:", all(r["ok"] for r in out))
