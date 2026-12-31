# evaluate_critic_divergence.py

import sys
import os
import json
import argparse
import glob
import re
import math
from typing import List, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import d3rlpy
import minari 
from d3rlpy.base import LearnableBase
from d3rlpy.dataset import Episode, Transition
from tqdm import tqdm 

# --- Project-Specific Imports ---
# This assumes your utility scripts are on the PYTHONPATH
# or in a discoverable location (e.g., 'minari_dataset_processing').
script_dir = os.path.dirname(os.path.abspath(__file__))
util_path = os.path.join(script_dir, "..") 
sys.path.insert(0, util_path)

try:
    from minari_dataset_processing.utility import (
        load_merged_dataset,
        load_model_with_fix
    )
except ImportError as e:
    print(f"Error: Could not import utility functions.")
    print(f"Please ensure 'load_merged_dataset', 'load_model_with_fix',")
    print(f"and 'sklearn' are available.")
    print(f"Details: {e}")
    sys.exit(1)

# ========================================================================
# SECTION 1: HELPER FUNCTIONS
# ========================================================================

def add_prefix_to_keys(stats: Dict[str, float], prefix: str) -> Dict[str, float]:
    """
    Helper to add a prefix (e.g., 'D_f_') to all keys in a dictionary.
    """
    return {f"{prefix}{k}": v for k, v in stats.items()}

def save_results_to_json(results: dict, save_dir: str, filename: str):
    """
    Saves a results dictionary to a JSON file.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    filepath = os.path.join(save_dir, filename)
    
    try:
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=4, default=convert)
        print(f"Results saved to {filepath}")
    except Exception as e:
        print(f"Error saving results to JSON: {e}")

def compute_critic_diff_stats(
    model1: LearnableBase, 
    model2: LearnableBase, 
    states_array_np: np.ndarray, 
    actions_array_np: np.ndarray,
    batch_size: int, 
    desc_label: str = "Critic Diff Batch"
) -> Dict[str, float]:
    """
    Computes absolute difference of Q-values |Q1(s,a) - Q2(s,a)|.
    """
    if len(states_array_np) == 0:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "count": 0}

    print(f"Computing Critic Value Difference over {len(states_array_np)} samples ({desc_label})...")
    
    # Ensure models are in eval mode (though predict_value typically handles this)
    # d3rlpy's predict_value usually handles numpy inputs directly.
    
    all_diffs: List[float] = []
    n_samples = len(states_array_np)
    
    for i in tqdm(range(0, n_samples, batch_size), desc=f"{desc_label}"):
        end_i = min(i + batch_size, n_samples)
        states_batch = states_array_np[i:end_i]
        actions_batch = actions_array_np[i:end_i]
        
        # predict_value returns (batch_size,) numpy array
        # We use standard=False to get the raw Q-value (expectation)
        q1 = model1.predict_value(states_batch, actions_batch)
        q2 = model2.predict_value(states_batch, actions_batch)
        
        # Calculate Absolute Difference (L1 distance between scalars)
        # diff shape: (batch_size,)
        diff = np.abs(q1 - q2)
        
        all_diffs.extend(diff.tolist())
    
    if not all_diffs:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "count": 0}
        
    final_diff_np = np.array(all_diffs)
    
    stats_dict = {
        "mean": np.mean(final_diff_np),
        "std": np.std(final_diff_np),
        "median": np.median(final_diff_np),
        "p90": np.percentile(final_diff_np, 90),
        "p99": np.percentile(final_diff_np, 99),
        "max": np.max(final_diff_np),
        "count": len(final_diff_np)
    }
    
    return stats_dict

def resolve_model_checkpoint(
    model_dir: str,
    require_model: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
) -> str:
    """Resolve the exact checkpoint that :func:`load_model_from_dir` will load."""
    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    if checkpoint_path is not None:
        resolved = os.path.abspath(os.path.expanduser(checkpoint_path))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Model checkpoint not found: {resolved}")
        return resolved

    if require_model is not None:
        required = os.path.join(model_dir, f"model_{require_model}.pt")
        if not os.path.isfile(required):
            raise FileNotFoundError(f"Required model checkpoint not found: {required}")
        return required

    numbered = []
    for model_file in glob.glob(os.path.join(model_dir, "model_*.pt")):
        match = re.search(r"model_(\d+)\.pt$", model_file)
        if match:
            numbered.append((int(match.group(1)), model_file))
    if numbered:
        return max(numbered, key=lambda item: item[0])[1]

    fallback = os.path.join(model_dir, "model.pt")
    if os.path.isfile(fallback):
        return fallback
    raise FileNotFoundError(f"No model_*.pt or model.pt files found in {model_dir}")


def load_model_from_dir(
    model_dir: str,
    gpu: int,
    require_model: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
) -> Tuple[LearnableBase, str]:
    """Load a d3rlpy model from a directory and an optional exact checkpoint."""
    print(f"Loading model from directory: {model_dir}")

    params_path = os.path.join(model_dir, "params.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"params.json not found in {model_dir}")

    with open(params_path, "r") as params_file:
        params = json.load(params_file)

    algo_name_key = "algorithm" if "algorithm" in params else "type"
    algo_name = params.get(algo_name_key)
    if not algo_name:
        raise ValueError(f"Could not find 'algorithm' or 'type' key in {params_path}")

    effective_gpu = gpu if gpu >= 0 and torch.cuda.is_available() else -1
    try:
        algo_class = getattr(d3rlpy.algos, algo_name)
        algo = algo_class.from_json(
            params_path,
            use_gpu=effective_gpu if effective_gpu >= 0 else False,
        )
    except AttributeError as error:
        raise ValueError(f"Algorithm '{algo_name}' not found in d3rlpy.algos") from error

    selected_model_path = resolve_model_checkpoint(
        model_dir,
        require_model=require_model,
        checkpoint_path=checkpoint_path,
    )
    print(f"Selected checkpoint: {os.path.basename(selected_model_path)}")
    load_model_with_fix(algo, selected_model_path, effective_gpu)
    print(f"Model weights loaded successfully from {selected_model_path}")
    return algo, os.path.basename(selected_model_path)


def dataset_directories(dataset: str, datasets: Sequence[str]) -> List[str]:
    """Build the dataset identifiers used by the unlearning data loader."""
    if dataset in ["halfcheetah", "walker2d", "hopper"]:
        prefix_path = "mujoco"
    elif dataset in ["antmaze", "pointmaze"]:
        prefix_path = "D4RL"
    else:
        prefix_path = ""
    return [
        f"{prefix_path}/{dataset}/{component}"
        if prefix_path
        else f"{dataset}/{component}"
        for component in datasets
    ]


def extract_transition_arrays(episodes) -> Tuple[np.ndarray, np.ndarray]:
    """Extract observation/action arrays from a d3rlpy episode collection."""
    transitions: List[Transition] = []
    for episode in episodes:
        transitions.extend(episode.transitions)
    if not transitions:
        return np.array([]), np.array([])
    return (
        np.asarray([transition.observation for transition in transitions]),
        np.asarray([transition.action for transition in transitions]),
    )


def _load_cost_task_split(
    dataset: str,
    datasets: Sequence[str],
    retained_ratios: Sequence[float],
    seed: int,
    shuffle: bool,
):
    dirs = dataset_directories(dataset, datasets)
    print(f"Targeting dataset directories: {dirs}")
    dataset_required, dataset_remained = load_merged_dataset(
        dirs,
        list(retained_ratios),
        seed,
        shuffle=shuffle,
    )
    print(f"Loaded {len(dataset_required)} 'required' (D_r) episodes.")
    print(f"Loaded {len(dataset_remained)} 'forget' (D_f) episodes.")
    return dataset_required, dataset_remained


def load_forget_transition_arrays(
    dataset: str,
    datasets: Sequence[str],
    retained_ratios: Sequence[float],
    seed: int,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load only D_f observation/action arrays for final critic evaluation."""
    _, dataset_remained = _load_cost_task_split(
        dataset, datasets, retained_ratios, seed, shuffle
    )
    return extract_transition_arrays(dataset_remained)


def load_critic_transition_arrays(
    dataset: str,
    datasets: Sequence[str],
    retained_ratios: Sequence[float],
    seed: int,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the cost task split and return D_f then D_r state/action arrays."""
    dataset_required, dataset_remained = _load_cost_task_split(
        dataset, datasets, retained_ratios, seed, shuffle
    )
    states_f, actions_f = extract_transition_arrays(dataset_remained)
    states_r, actions_r = extract_transition_arrays(dataset_required)
    return states_f, actions_f, states_r, actions_r

# ========================================================================
# SECTION 2: MAIN EXECUTION
# ========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Calculate Critic Divergence (Q-value difference) between two d3rlpy models."
    )
    
    # --- Args for Model Loading ---
    parser.add_argument('--model-path-1', type=str, required=True,
                        help="Path to the directory of the first model (model 1)")
    parser.add_argument('--model-path-2', type=str, required=True,
                        help="Path to the directory of the second model (model 2)")
    
    # --- Args for Data Loading ---
    parser.add_argument('--dataset', type=str, required=True,
                        help="Task name (e.g., 'pointmaze', 'antmaze')")
    parser.add_argument('--datasets', type=str, nargs='+', required=True,
                        help="List of all sub-dataset names involved")
    parser.add_argument(
        '--retained-ratios', 
        type=float, 
        nargs='+', 
        required=True,
        help="List of ratios (0.0 to 1.0) to keep (D_r)."
    )
    parser.add_argument('--seed', type=int, default=42,
                        help="Seed for the data split")
    parser.add_argument(
        '--shuffle', type=int, choices=(0, 1), default=1,
        help="Whether partial-ratio dataset splits are shuffled (default: 1).",
    )

    # --- Args for Execution & Saving ---
    parser.add_argument('--gpu', type=int, default=0,
                        help="GPU ID (-1 for CPU)")
    parser.add_argument('--batch-size', type=int, default=512,
                        help="Batch size for calculation (to avoid OOM)")
    parser.add_argument('--require-model', type=int, default=None,
                        help="read the required model, read the lateset if it is None")
    parser.add_argument('--save-dir', type=str, default="stats_results_critic",
                        help="Directory to save the results JSON file.")
    

    args = parser.parse_args()
    
    if len(args.retained_ratios) != len(args.datasets):
        raise ValueError("--retained-ratios list must have the same length as --datasets list.")
    
    d3rlpy.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    print(f"Using device: {device}")

    # --- 1. Load Models ---
    model1, model1_name = load_model_from_dir(args.model_path_1, args.gpu)
    model2, model2_name = load_model_from_dir(args.model_path_2, args.gpu, require_model= args.require_model)

    # --- 2. Load Data ---
    print("Loading and splitting datasets (replicating unlearning script logic)...")
    states_f_np, actions_f_np, states_r_np, actions_r_np = (
        load_critic_transition_arrays(
            args.dataset,
            args.datasets,
            args.retained_ratios,
            args.seed,
            shuffle=bool(args.shuffle),
        )
    )
    print(f"Extracted {len(states_f_np)} samples from D_f.")
    print(f"Extracted {len(states_r_np)} samples from D_r.")

    if len(states_f_np) == 0:
        print("Warning: The 'forget set' (D_f) is empty.")
    if len(states_r_np) == 0:
        print("Warning: The 'required set' (D_r) is empty.")

    # --- 4. Compute Statistics ---
    combined_stats = {}
    metric_used = "CriticValueDiff"

    # Compute for D_f
    stats_f = compute_critic_diff_stats(
        model1, model2, states_f_np, actions_f_np, args.batch_size, desc_label="Critic Diff on D_f"
    )
    # Compute for D_r
    stats_r = compute_critic_diff_stats(
        model1, model2, states_r_np, actions_r_np, args.batch_size, desc_label="Critic Diff on D_r"
    )

    # --- 5. Merge Results ---
    combined_stats.update(add_prefix_to_keys(stats_f, "D_f_"))
    combined_stats.update(add_prefix_to_keys(stats_r, "D_r_"))
    
    # Print Summary
    print(f"\n=== {metric_used} Summary (Mean Absolute Diff) ===")
    print(f"D_f (Forget) Mean:  {combined_stats['D_f_mean']:.6f} (N={combined_stats['D_f_count']})")
    print(f"D_r (Retain) Mean:  {combined_stats['D_r_mean']:.6f} (N={combined_stats['D_r_count']})")
    print(f"===============================\n")

    # --- 6. Save Results ---
    results_data = {
        "model_1_path": args.model_path_1,
        "model_1_name": model1_name,
        "model_2_path": args.model_path_2,
        "model_2_name": model2_name,
        "metric_type": metric_used,
        "dataset_name": args.dataset,
        "dataset_components": args.datasets,
        "retained_ratios": args.retained_ratios,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "critic_diff_statistics": combined_stats 
    }
    
    # Construct save path
    ratios_str = "_".join([str(r) for r in args.retained_ratios])
    folder_prefix = "stats_critic_"
    # e.g. stats_critic_hopper/ratios_0.1/name_...
    save_path = folder_prefix + args.dataset + "/ratios_" + ratios_str + "/name_" + args.model_path_2.replace(".", "")
    
    os.makedirs(os.path.join(args.save_dir, save_path), exist_ok=True)
    json_filename = f"seed{args.seed}.json"
    
    save_results_to_json(results_data, os.path.join(args.save_dir, save_path), json_filename)

if __name__ == "__main__":
    main()