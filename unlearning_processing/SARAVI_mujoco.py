# Similar to TrajDeleter's implementation for MuJoCo tasks, we adopt 
# separate configurations and schedules for each base RL algorithm.
# The code is re-organized to support SARAVI's unlearning framework.

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import d3rlpy
import numpy as np
import torch
import torch.nn.functional as F
from d3rlpy.dataset import TransitionMiniBatch
from d3rlpy.logger import D3RLPyLogger
from d3rlpy.metrics.scorer import evaluate_on_environment
from d3rlpy.torch_utility import TorchMiniBatch
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minari_dataset_processing.utility import (
    FlattenDictObsWrapper, load_merged_dataset, load_model_with_fix, parse_dataset_dir,
)

TD3BC_NAMES = ("TD3PLUSBC", "TD3+BC")
TD3BC_LR_SCALES = {"hopper": 0.25, "walker2d": 0.25, "halfcheetah": 1.0}
METRICS = (
    "step", "critic_loss/original_retained", "actor_loss/retained", "imitator_loss",
    "actor_loss/combined", "actor_loss/forgotten", "actor_loss/forgotten_weighted",
    "actor_weight/forgotten",
    "custom_loss/ratio_loss", "custom_lossloss_self_stable", "custom_loss/loss_alignment",
    "custom_stats/advantage_mean_f", "custom_stats/std_adv_ratio", "critic_loss/v_loss",
)


def batches(transitions, size, seed, impl):
    indices = np.arange(len(transitions))
    rng = np.random.default_rng(seed)
    while True:
        rng.shuffle(indices)
        for start in range(0, max(1, len(indices) - size + 1), size):
            batch = TransitionMiniBatch([transitions[i] for i in indices[start:start + size]])
            yield batch, TorchMiniBatch(
                batch, device=impl.device, scaler=impl.scaler,
                action_scaler=impl.action_scaler, reward_scaler=impl.reward_scaler,
            )


@torch.no_grad()
def state_value(impl, obs):
    batch = SimpleNamespace(observations=obs, next_observations=obs, device=impl.device)
    values = impl.compute_target(batch)
    if values.ndim == 3:
        values = values.mean(dim=0)
    return values.reshape(len(obs), -1).mean(dim=1)


def clip_advantage(x):
    return x.clamp(torch.quantile(x, 0.05), torch.quantile(x, 0.95))


def penalty(impl, ref, retain, forget, ratio, td3bc):
    q = impl._q_func(forget.observations, forget.actions, "mean").view(-1)
    with torch.no_grad():
        qr = impl._q_func(retain.observations, retain.actions, "mean").view(-1)
        vf = state_value(impl, forget.observations)
        state_value(impl, retain.observations)
        vf_ref = state_value(ref, forget.observations)
        vr_ref = state_value(ref, retain.observations)
        weight = ((q - vf).std() / (q - vf_ref).std()).clamp(0.01, 0.99)

    advantage = q - vf_ref
    r, f = clip_advantage(qr - vr_ref), clip_advantage(advantage)
    mr, sr = r.mean(), r.std()
    mf, sf = f.mean(), f.std()
    levels = torch.linspace(0, 1, 32 if td3bc else 16, device=q.device)
    r_quantiles = torch.quantile((r - mr) / (sr + 1e-6), levels)
    f_quantiles = torch.quantile((f - mf) / (sf + 1e-6), levels)
    ratio_loss = -f.std().log()
    shape_loss = (F.mse_loss if td3bc else F.l1_loss)(f_quantiles, r_quantiles)
    delta = sf.log() - sr.log()
    scale_loss = delta.abs() if td3bc else delta.square()
    scale = weight * (1 - ratio)
    loss = scale * ratio_loss + scale * 0.5 * shape_loss + scale * 0.5 * scale_loss
    return loss, {
        "custom_loss/ratio_loss": ratio_loss.item(),
        "custom_lossloss_self_stable": (shape_loss + scale_loss).item(),
        "custom_loss/loss_alignment": 0.0,
        "custom_stats/advantage_mean_f": advantage.mean().item(),
        "custom_stats/std_adv_ratio": weight.item(),
    }


def optimize(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


@dataclass(frozen=True)
class Schedule:
    critic: str
    actor: str
    actor_interval: int = 1
    target_interval: int = 1
    auxiliary: int = 0
    batch_per_set: int = 256


SCHEDULES = {
    "BCQ": Schedule("split", "separate", auxiliary=1),
    "BEAR": Schedule("split", "combined", actor_interval=2, target_interval=2, auxiliary=1),
    "IQL": Schedule("joint", "combined", actor_interval=2, target_interval=2, auxiliary=1, batch_per_set=128),
    "PLASP": Schedule("split", "retained", auxiliary=1, batch_per_set=128),
    "TD3PLUSBC": Schedule("split", "retained", actor_interval=2, target_interval=2, batch_per_set=128),
}


def schedule_for(args):
    name = args.algo.upper()
    name = {"TD3+BC": "TD3PLUSBC", "PLASWITHPERTURBATION": "PLASP"}.get(name, name)
    if name not in SCHEDULES:
        raise ValueError(f"Unsupported pick v4 algorithm: {name}")
    return SCHEDULES[name]


def update_actor(impl, retain, forget, mode, ratio, metrics):
    if mode == "combined":
        batch = SimpleNamespace(
            observations=torch.cat((forget.observations, retain.observations)),
            actions=torch.cat((forget.actions, retain.actions)),
        )
        loss = impl.compute_actor_loss(batch)
        metrics["actor_loss/combined"].append(loss.item())
    elif mode in ("retained", "weighted", "forgotten"):
        if mode in ("retained", "weighted"):
            loss = impl.compute_actor_loss(retain)
            metrics["actor_loss/retained"].append(loss.item())
        if mode in ("forgotten", "weighted"):
            loss_f = impl.compute_actor_loss(forget)
            weighted = (1.0 - ratio) * loss_f
            metrics["actor_loss/forgotten"].append(loss_f.item())
            metrics["actor_loss/forgotten_weighted"].append(weighted.item())
            metrics["actor_weight/forgotten"].append(1.0 - ratio)
            loss = ratio * loss + weighted if mode == "weighted" else weighted
    else:
        raise ValueError(f"Unknown actor update: {mode}")
    optimize(impl._actor_optim, loss)


def log_metrics(logger, step, metrics):
    averages = {k: np.mean(v) for k, v in metrics.items()}
    with (Path(logger._logdir) / "unlearning_metrics.csv").open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRICS)
        if not stream.tell():
            writer.writeheader()
        writer.writerow({"step": step, **averages})
    logger.commit(averages, step)
    metrics.clear()


def custom_unlearning_loop(algo, ref_algo, transitions_r, transitions_f, args, logger, eval_env):
    if not transitions_r or not transitions_f:
        raise ValueError("Both retained and forgotten transitions are required.")
    impl = algo.impl
    td3bc = args.algo.upper() in TD3BC_NAMES
    schedule = schedule_for(args)
    joint = schedule.critic == "joint"
    with (Path(logger._logdir) / "schedule.json").open("w") as stream:
        json.dump(asdict(schedule), stream, indent=2)

    steps = round(args.unlearning_steps * 0.5)
    ratio = float(np.clip(len(transitions_r) / (len(transitions_r) + len(transitions_f)), 0.01, 0.99))
    retained = batches(transitions_r, schedule.batch_per_set, args.seed, impl)
    forgotten = batches(transitions_f, schedule.batch_per_set, args.seed + 1, impl)
    print(f"Iterations={steps}, {schedule}")
    metrics = defaultdict(list)
    for step in tqdm(range(1, steps + 1), desc="Unlearning"):
        raw, retain = next(retained)
        _, forget = next(forgotten)
        index = step - 1
        actor_due = index % schedule.actor_interval == 0
        auxiliary_due = schedule.auxiliary and index % schedule.auxiliary == 0
        if auxiliary_due and hasattr(impl, "update_imitator"):
            metrics["imitator_loss"].append(impl.update_imitator(raw))
        if auxiliary_due and hasattr(impl, "update_value_func"):
            value_loss = impl.compute_value_loss(retain)
            optimize(impl._value_optim, value_loss)
            metrics["critic_loss/v_loss"].append(value_loss.item())

        critic = impl.compute_critic_loss(retain, impl.compute_target(retain))
        if not joint:
            optimize(impl._critic_optim, critic)
            if actor_due and schedule.actor == "separate":
                update_actor(impl, retain, forget, "retained", ratio, metrics)

        loss, stats = penalty(impl, ref_algo.impl, retain, forget, ratio, td3bc)
        loss = args.lambda_penalty * loss
        optimize(impl._critic_optim, critic + loss if joint else loss)
        if actor_due:
            mode = "forgotten" if schedule.actor == "separate" else schedule.actor
            update_actor(impl, retain, forget, mode, ratio, metrics)
        if index % schedule.target_interval == 0:
            if hasattr(impl, "update_critic_target"):
                impl.update_critic_target()
            if hasattr(impl, "update_actor_target"):
                impl.update_actor_target()

        metrics["critic_loss/original_retained"].append(critic.item())
        for key, value in stats.items():
            metrics[key].append(value)
        if step % args.logging_steps == 0 or step == steps:
            log_metrics(logger, step, metrics)
        if step % args.eval_for_record_interval == 0 and eval_env is not None:
            score = evaluate_on_environment(eval_env, n_trials=10)(algo)
            logger.add_metric("evaluation_mean_reward", score)
        if step % args.eval_interval == 0 or step == steps:
            algo.save_model(str(Path(logger._logdir) / f"model_{step}.pt"))


def load_models(args):
    folder = Path(args.model_to_unlearn_dir)
    params = folder / "params.json"
    name = json.loads(params.read_text()).get("algorithm", args.algo)
    cls = getattr(d3rlpy.algos, name)
    device = args.gpu if args.gpu >= 0 else False
    algo = cls.from_json(str(params), use_gpu=device)
    ref = cls.from_json(str(params), use_gpu=device)
    files = (p for p in folder.glob("model_*.pt") if p.stem[6:].isdigit())
    checkpoint = max(files, key=lambda p: int(p.stem[6:]), default=folder / "model.pt")
    for model in (algo, ref):
        load_model_with_fix(model, str(checkpoint), args.gpu)
    if args.algo.upper() in TD3BC_NAMES:
        scale = args.actor_lr_scale
        if scale is None:
            scale = TD3BC_LR_SCALES.get(args.dataset.lower(), 1.0)
        if scale != 1.0:
            for group in algo.impl._actor_optim.param_groups:
                group["lr"] *= scale
            algo._actor_learning_rate = algo.impl._actor_optim.param_groups[0]["lr"]
    for attr in ("_policy", "_q_func", "_targ_q_func", "_value_func", "_imitator",
                 "_targ_policy", "_perturbation", "_targ_perturbation"):
        net = getattr(ref.impl, attr, None)
        if net is not None:
            net.eval().requires_grad_(False)
    return algo, ref


def run_unlearning(args):
    seed_dir = ("seed_" if args.shuffle == 1 else "no_shuffle_seed_") + str(args.seed)
    ratios = "_".join(map(str, args.retained_ratios))
    log_dir = (
        Path(args.log_dir) / args.dataset / "_".join(args.datasets) / seed_dir
        / f"Unlearning_{args.algo}_steps_{args.unlearning_steps}"
        / f"lambda{args.lambda_penalty}_UDRU_" / f"ratios_{ratios}"
        / args.uncertainty_file_f.replace(".npy", "")
    )
    component = "q_func" if "q" in args.component_to_analyze else "policy_network"
    logger = D3RLPyLogger(experiment_name=component, root_dir=str(log_dir), with_timestamp=True)
    algo, ref = load_models(args)
    retained, forgotten = load_merged_dataset(
        parse_dataset_dir(args.dataset, args.datasets), args.retained_ratios,
        args.seed, shuffle=args.shuffle == 1,
    )
    env = None
    try:
        dataset = (retained._datasets or forgotten._datasets)[-1]
        env = FlattenDictObsWrapper(dataset.recover_environment(eval_env=True), is_antmaze=args.dataset == "antmaze")
        d3rlpy.seed(args.seed)
        env.action_space.seed(args.seed)
        env.observation_space.seed(args.seed)
    except Exception as exc:
        print(f"Warning: Could not create evaluation env. {exc}")

    try:
        train, _ = train_test_split(retained, random_state=args.seed, test_size=0.01, shuffle=True)
        transitions_r = [t for episode in train for t in episode.transitions]
        transitions_f = [t for episode in forgotten for t in episode.transitions]
        algo.save_params(logger)
        custom_unlearning_loop(algo, ref, transitions_r, transitions_f, args, logger, env)
    finally:
        if env is not None:
            env.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-to-unlearn-dir", required=True)
    parser.add_argument("--log-dir", default="SARAVI")
    parser.add_argument("--dataset", default="pointmaze")
    parser.add_argument("--algo", help="Algorithm name (defaults to the checkpoint's params.json).")
    parser.add_argument("--gpu", type=int, help="Defaults to GPU 0 for BCQ and CPU (-1) otherwise.")
    parser.add_argument("--datasets", nargs="+", default=["large-dense-v2", "umaze-dense-v2", "medium-dense-v2"])
    parser.add_argument("--retained-ratios", type=float, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uncertainty-file-f", default="forget_similarities.npy")
    parser.add_argument("--unlearning-steps", type=int, default=20000,
                        help="Logical budget T. All algorithms run round(T / 2) iterations.")
    parser.add_argument("--lambda-penalty", type=float, default=1.0)
    parser.add_argument("--noise-beta", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=500)
    parser.add_argument("--eval-for-record-interval", type=int, default=10000)
    parser.add_argument("--eval-interval", type=int, default=10000)
    parser.add_argument("--uncertainty-or-similarity", default="similarity")
    parser.add_argument("--fixed-threshold-or-quantile", default="quantile")
    parser.add_argument("--value-for-quantile-or-threshold", type=float, default=0.8)
    parser.add_argument("--component_to_analyze", default="q_network")
    parser.add_argument("--shuffle", type=int, default=1)
    parser.set_defaults(actor_lr_scale=None)
    args = parser.parse_args(argv)

    if args.unlearning_steps < 2:
        parser.error("--unlearning-steps must be at least 2.")
    if args.retained_ratios is None:
        args.retained_ratios = [1.0] * len(args.datasets)
    if len(args.retained_ratios) != len(args.datasets):
        parser.error("--retained-ratios and --datasets must have the same length.")
    if f"seed_{args.seed}" not in args.model_to_unlearn_dir:
        parser.error("Potential seed mismatch in --model-to-unlearn-dir.")
    if args.algo is None:
        with (Path(args.model_to_unlearn_dir) / "params.json").open() as f:
            algorithm = json.load(f).get("algorithm")
        if not algorithm:
            parser.error("Specify --algo when params.json has no algorithm.")
        args.algo = {"PLASWITHPERTURBATION": "PLASP"}.get(algorithm.upper(), algorithm.upper())
    try:
        schedule_for(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.gpu is None:
        args.gpu = 0 if args.algo.upper() == "BCQ" else -1
    for part in Path(args.model_to_unlearn_dir).parts:
        if "POISONED" in part:
            args.log_dir = "POISONED" + part.split("POISONED")[-1] + args.log_dir
            break

    args.eval_interval = min(args.eval_interval, args.unlearning_steps)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    return run_unlearning(args)


if __name__ == "__main__":
    main()
