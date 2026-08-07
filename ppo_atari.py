# Reproduce the 49-game Atari experiment in Schulman et al. (2017).
# A full reproduction is: python ppo_atari.py --game all
# Build the 49 curves and Table 6 report with: python ppo_atari.py --plot

import argparse
import csv
import glob
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, replace

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from ppo_continuous import CSVLogger, _default_log_dir as default_log_dir, layer_init


gym.register_envs(ale_py)


# Table 6 lists mean final scores from three trials after 40M game frames
PAPER_SCORES = [
    ("Alien", 1850.3),
    ("Amidar", 674.6),
    ("Assault", 4971.9),
    ("Asterix", 4532.5),
    ("Asteroids", 2097.5),
    ("Atlantis", 2311815.0),
    ("BankHeist", 1280.6),
    ("BattleZone", 17366.7),
    ("BeamRider", 1590.0),
    ("Bowling", 40.1),
    ("Boxing", 94.6),
    ("Breakout", 274.8),
    ("Centipede", 4386.4),
    ("ChopperCommand", 3516.3),
    ("CrazyClimber", 110202.0),
    ("DemonAttack", 11378.4),
    ("DoubleDunk", -14.9),
    ("Enduro", 758.3),
    ("FishingDerby", 17.8),
    ("Freeway", 32.5),
    ("Frostbite", 314.2),
    ("Gopher", 2932.9),
    ("Gravitar", 737.2),
    ("IceHockey", -4.2),
    ("Jamesbond", 560.7),
    ("Kangaroo", 9928.7),
    ("Krull", 7942.3),
    ("KungFuMaster", 23310.3),
    ("MontezumaRevenge", 42.0),
    ("MsPacman", 2096.5),
    ("NameThisGame", 6254.9),
    ("Pitfall", -32.9),
    ("Pong", 20.7),
    ("PrivateEye", 69.5),
    ("Qbert", 14293.3),
    ("Riverraid", 8393.6),
    ("RoadRunner", 25076.0),
    ("Robotank", 5.5),
    ("Seaquest", 1204.5),
    ("SpaceInvaders", 942.5),
    ("StarGunner", 32689.0),
    ("Tennis", -14.8),
    ("TimePilot", 4342.0),
    ("Tutankham", 254.4),
    ("UpNDown", 95445.0),
    ("Venture", 0.0),
    ("VideoPinball", 37389.0),
    ("WizardOfWor", 4185.3),
    ("Zaxxon", 5008.7),
]

ATARI_49_GAMES = [row[0] for row in PAPER_SCORES]
PAPER_BY_GAME = dict(PAPER_SCORES)


@dataclass
class Args:
    game: str = "Pong"
    seed: int = 0
    total_timesteps: int = 10_000_000
    num_envs: int = 8
    num_steps: int = 128
    update_epochs: int = 3
    minibatch_size: int = 32 * 8
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.1
    vf_coef: float = 1.0
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    cuda: bool = True
    log_dir: str = ""


# Convert paper game name to modern ALE environment ID
def resolve_env_id(game):
    if "/" in game or "-v" in game:
        return game
    return f"ALE/{canonical_game(game)}-v5"


# Normalize game names to paper
def canonical_game(game):
    name = game.split("/")[-1]
    name = name.split("NoFrameskip")[0]
    if "-v" in name:
        name = name.rsplit("-v", 1)[0]
    matches = {paper_game.lower(): paper_game for paper_game in ATARI_49_GAMES}
    return matches.get(name.lower(), name.replace("/", "_"))


class EpisodicLifeEnv(gym.Wrapper):
    # Tracks lives without lost life -> reset
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.real_done = True

    # End a learner episode when a life is lostt
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.real_done = terminated or truncated
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    # Reset the game only at true terminal state
    def reset(self, *, seed=None, options=None):
        if self.real_done:
            obs, info = self.env.reset(seed=seed, options=options)
        else:
            # A life loss ends a learner episode without resetting the game.
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(seed=seed, options=options)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class FireResetEnv(gym.Wrapper):
    # Automatically handles FIRE when needed to start game
    def __init__(self, env):
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings()
        if len(meanings) < 3 or meanings[1] != "FIRE":
            raise ValueError(f"{env.spec.id} has an unexpected FIRE action layout")

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        for action in (1, 2):
            obs, _, terminated, truncated, step_info = self.env.step(action)
            info.update(step_info)
            if terminated or truncated:
                obs, info = self.env.reset(options=options)
        return obs, info


# Builds a callable that creates one Atari actor
def make_env(env_id, seed, rank):
    def thunk():
        env = gym.make(env_id, frameskip=1, repeat_action_probability=0.0)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.AtariPreprocessing(
            env,
            noop_max=30,
            frame_skip=4,
            screen_size=84,
            terminal_on_life_loss=False,
            grayscale_obs=True,
            scale_obs=False,
        )
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = gym.wrappers.FrameStackObservation(env, stack_size=4)
        env.action_space.seed(seed + rank)
        return env

    return thunk


class Agent(nn.Module):
    # Build the shared Atari heads and utilized neural net
    def __init__(self, action_count):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 16, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(16, 32, kernel_size=4, stride=2)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(32 * 9 * 9, 256)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(256, action_count), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    # Scale pixels and encode a batch of frames
    def features(self, obs):
        return self.network(obs.float().div(255.0))

    # Estimate state values
    def get_value(self, obs):
        return self.critic(self.features(obs))

    # Sample/score actions and return their values
    def get_action_and_value(self, obs, action=None):
        hidden = self.features(obs)
        dist = Categorical(logits=self.actor(hidden))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(hidden)


# Converts to Python float
def scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


# Extract completed full-game returns from vector step
def episode_records(infos, num_envs, allowed=None):
    records = []
    if allowed is None:
        allowed = np.ones(num_envs, dtype=bool)
    if "episode" in infos:
        mask = np.logical_and(allowed, infos.get("_episode", allowed))
        episode = infos["episode"]
        for index in np.flatnonzero(mask):
            records.append((scalar(episode["r"][index]), scalar(episode["l"][index])))
    if "final_info" in infos:
        mask = np.logical_and(allowed, infos.get("_final_info", allowed))
        final_info = infos["final_info"]
        if isinstance(final_info, dict):
            records.extend(episode_records(final_info, num_envs, mask))
        else:
            for index in np.flatnonzero(mask):
                info = final_info[index]
                if info and "episode" in info:
                    episode = info["episode"]
                    records.append((scalar(episode["r"]), scalar(episode["l"])))
    return records


# Train one PPO trial, logging metrics
def train(args):
    batch_size = args.num_envs * args.num_steps
    if args.minibatch_size > batch_size or batch_size % args.minibatch_size:
        raise ValueError("minibatch_size must divide num_envs * num_steps")
    num_updates = args.total_timesteps // batch_size
    if num_updates < 1:
        raise ValueError("total_timesteps must cover at least one complete rollout")
    actual_timesteps = num_updates * batch_size
    log_dir = args.log_dir or default_log_dir()
    env_id = resolve_env_id(args.game)
    game_name = canonical_game(args.game)
    run_name = f"atari__{game_name}__seed{args.seed}__{int(time.time())}"
    run_dir = os.path.join(log_dir, run_name)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(
        f"[{run_name}] device={device} updates={num_updates} "
        f"timesteps={actual_timesteps} game_frames={actual_timesteps * 4}"
    )

    logger = CSVLogger(os.path.join(run_dir, "metrics.csv"))
    tb_writer = None
    envs = None
    try:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(os.path.join(run_dir, "tb"))
            settings = replace(args, log_dir=log_dir)
            text = "\n".join(f"{key}={value}" for key, value in asdict(settings).items())
            tb_writer.add_text("hyperparameters", text)
        except Exception as exc:
            print(f"[warn] TensorBoard unavailable ({exc}); using CSV only")

        if not hasattr(gym.vector, "AutoresetMode"):
            raise RuntimeError("Gymnasium 1.1 or newer is required for same-step vector resets")
        envs = gym.vector.AsyncVectorEnv(
            [make_env(env_id, args.seed, rank) for rank in range(args.num_envs)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        if not isinstance(envs.single_action_space, gym.spaces.Discrete):
            raise TypeError("Atari PPO requires a discrete action space")
        if envs.single_observation_space.shape != (4, 84, 84):
            raise ValueError(f"expected 4x84x84 observations, got {envs.single_observation_space.shape}")

        agent = Agent(envs.single_action_space.n).to(device)
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
        obs = torch.empty(
            (args.num_steps, args.num_envs, 4, 84, 84), dtype=torch.uint8, device=device
        )
        actions = torch.empty((args.num_steps, args.num_envs), dtype=torch.long, device=device)
        logprobs = torch.empty((args.num_steps, args.num_envs), device=device)
        rewards = torch.empty((args.num_steps, args.num_envs), device=device)
        dones = torch.empty((args.num_steps, args.num_envs), device=device)
        values = torch.empty((args.num_steps, args.num_envs), device=device)
        next_obs_np, _ = envs.reset(seed=[args.seed + rank for rank in range(args.num_envs)])
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.uint8, device=device)
        next_done = torch.zeros(args.num_envs, device=device)
        last_scores = deque(maxlen=100)
        global_step = 0
        start_time = time.time()

        for update in range(1, num_updates + 1):
            alpha = 1.0 - (update - 1.0) / num_updates
            learning_rate = args.learning_rate * alpha
            clip_coef = args.clip_coef * alpha
            optimizer.param_groups[0]["lr"] = learning_rate

            for step in range(args.num_steps):
                global_step += args.num_envs
                obs[step] = next_obs
                dones[step] = next_done
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                actions[step] = action
                logprobs[step] = logprob
                values[step] = value.flatten()

                next_obs_np, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
                rewards[step] = torch.as_tensor(np.sign(reward), dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(next_obs_np, dtype=torch.uint8, device=device)
                next_done = torch.as_tensor(
                    np.logical_or(terminated, truncated), dtype=torch.float32, device=device
                )

                for episode_return, episode_length in episode_records(infos, args.num_envs):
                    last_scores.append(episode_return)
                    logger.log(global_step, "episodic_return", episode_return)
                    logger.log(global_step, "episodic_length", episode_length)
                    if tb_writer:
                        tb_writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        tb_writer.add_scalar("charts/episodic_length", episode_length, global_step)

            with torch.no_grad():
                next_value = agent.get_value(next_obs).flatten()
                advantages = torch.zeros_like(rewards)
                gae = torch.zeros(args.num_envs, device=device)
                for step in reversed(range(args.num_steps)):
                    if step == args.num_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_values = next_value
                    else:
                        next_nonterminal = 1.0 - dones[step + 1]
                        next_values = values[step + 1]
                    delta = (
                        rewards[step]
                        + args.gamma * next_values * next_nonterminal
                        - values[step]
                    )
                    gae = delta + args.gamma * args.gae_lambda * next_nonterminal * gae
                    advantages[step] = gae
                returns = advantages + values

            flat_obs = obs.reshape((-1, 4, 84, 84))
            flat_actions = actions.reshape(-1)
            flat_logprobs = logprobs.reshape(-1)
            flat_advantages = advantages.reshape(-1)
            flat_returns = returns.reshape(-1)
            clipfracs = []
            approx_kls = []

            for _ in range(args.update_epochs):
                indices = torch.randperm(batch_size, device=device)
                for start in range(0, batch_size, args.minibatch_size):
                    mb = indices[start : start + args.minibatch_size]
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        flat_obs[mb], flat_actions[mb]
                    )
                    logratio = newlogprob - flat_logprobs[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kls.append(((ratio - 1.0) - logratio).mean().item())
                        clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                    mb_advantages = flat_advantages[mb]
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std(unbiased=False) + 1e-8
                    )
                    policy_loss = torch.max(
                        -mb_advantages * ratio,
                        -mb_advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                    ).mean()
                    value_loss = ((newvalue.flatten() - flat_returns[mb]) ** 2).mean()
                    entropy_mean = entropy.mean()
                    loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy_mean
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

            metrics = {
                "value_loss": value_loss.item(),
                "policy_loss": policy_loss.item(),
                "entropy": entropy_mean.item(),
                "approx_kl": float(np.mean(approx_kls)),
                "clipfrac": float(np.mean(clipfracs)),
                "learning_rate": learning_rate,
                "clip_coef": clip_coef,
                "sps": int(global_step / (time.time() - start_time)),
            }
            for metric, value in metrics.items():
                logger.log(global_step, metric, value)
                if tb_writer:
                    group = "charts" if metric in {"sps", "learning_rate", "clip_coef"} else "losses"
                    tb_writer.add_scalar(f"{group}/{metric}", value, global_step)
            if update == 1 or update % 100 == 0 or update == num_updates:
                print(
                    f"[{args.game}|seed {args.seed}] update {update}/{num_updates} "
                    f"step={global_step} score_100="
                    f"{np.mean(last_scores):.1f} sps={metrics['sps']}"
                    if last_scores
                    else f"[{args.game}|seed {args.seed}] update {update}/{num_updates} "
                    f"step={global_step} score_100=n/a sps={metrics['sps']}"
                )

        if last_scores:
            final_score = float(np.mean(last_scores))
            logger.log(global_step, "final_score", final_score)
            logger.log(global_step, "final_episode_count", len(last_scores))
            if tb_writer:
                tb_writer.add_scalar("charts/final_score", final_score, global_step)
            print(f"[{run_name}] final last-{len(last_scores)} score: {final_score:.1f}")
        else:
            print(f"[{run_name}] no full games completed; final score unavailable")
        print(f"[{run_name}] finished in {time.time() - start_time:.0f}s")
    finally:
        if envs is not None:
            envs.close()
        logger.close()
        if tb_writer:
            tb_writer.close()


# Load returns and completion data from file
def read_metrics(path):
    returns = []
    final_score = None
    max_step = 0
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            step = int(float(row["global_step"]))
            value = float(row["value"])
            max_step = max(max_step, step)
            if row["metric"] == "episodic_return":
                returns.append((step, value))
            elif row["metric"] == "final_score":
                final_score = value
    return returns, final_score, max_step


# Select the best run for each game (completeness/recency)
def collect_runs(log_dir):
    best = {}
    pattern = os.path.join(log_dir, "atari__*__seed*__*", "metrics.csv")
    for path in glob.glob(pattern):
        name = os.path.basename(os.path.dirname(path))
        parts = name.split("__")
        if len(parts) != 4 or parts[0] != "atari" or not parts[2].startswith("seed"):
            continue
        game = parts[1]
        try:
            seed = int(parts[2][4:])
            returns, final_score, max_step = read_metrics(path)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[skip] {path}: {exc}")
            continue
        key = (game, seed)
        rank = (final_score is not None, max_step, os.path.getmtime(path))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, returns, final_score, path)
    runs = {game: {} for game in ATARI_49_GAMES}
    for (game, seed), (_, returns, final_score, path) in best.items():
        if game in runs:
            runs[game][seed] = {
                "returns": returns,
                "final_score": final_score,
                "path": path,
            }
    return runs


# Convert individual returns to mean-based learning curve
def rolling_curve(returns, window=100):
    values = deque(maxlen=window)
    steps = []
    means = []
    for step, value in sorted(returns):
        values.append(value)
        steps.append(step * 4 / 1_000_000)
        means.append(float(np.mean(values)))
    return np.asarray(steps), np.asarray(means)


# Draw one game's seed curves and published PPO score.
def draw_game(ax, game, seed_runs, title=True):
    for seed, run in sorted(seed_runs.items()):
        x, y = rolling_curve(run["returns"])
        if len(x):
            ax.plot(x, y, linewidth=1.0, label=f"seed {seed}")
    ax.axhline(PAPER_BY_GAME[game], color="black", linestyle="--", linewidth=0.8, label="paper")
    ax.set_xlim(0, 40)
    if title:
        ax.set_title(game)
    ax.grid(alpha=0.2)


# Write published/reproduced PPO final scores
def write_report(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "table6_scores.csv")
    rows = []
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "game",
                "paper_ppo",
                "reproduced_ppo_mean",
                "reproduced_ppo_std",
                "completed_seeds",
            ]
        )
        for game, ppo in PAPER_SCORES:
            scores = [
                run["final_score"]
                for run in runs[game].values()
                if run["final_score"] is not None
            ]
            mean = float(np.mean(scores)) if scores else None
            std = float(np.std(scores)) if scores else None
            rows.append((game, ppo, mean, std, len(scores)))
            writer.writerow(
                [
                    game,
                    ppo,
                    "" if mean is None else f"{mean:.6g}",
                    "" if std is None else f"{std:.6g}",
                    len(scores),
                ]
            )
    print(f"wrote {path}")
    print("game                     paper PPO   reproduced PPO mean ± seed std")
    for game, paper, mean, std, count in rows:
        reproduced = "n/a" if mean is None else f"{mean:.1f} ± {std:.1f} (n={count})"
        print(f"{game:24} {paper:10.1f}   {reproduced}")


# Generate the 49 curves, combined figure, and score report
def plot_results(log_dir, out_dir):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("plotting requires matplotlib") from exc

    runs = collect_runs(log_dir)
    os.makedirs(out_dir, exist_ok=True)
    curves_dir = os.path.join(out_dir, "curves")
    os.makedirs(curves_dir, exist_ok=True)

    for game in ATARI_49_GAMES:
        fig, ax = plt.subplots(figsize=(6, 4))
        draw_game(ax, game, runs[game])
        ax.set_xlabel("Game frames (millions)")
        ax.set_ylabel("Rolling mean return (100 games)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(curves_dir, f"{game}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(7, 7, figsize=(20, 20))
    for ax, game in zip(axes.flat, ATARI_49_GAMES):
        draw_game(ax, game, runs[game])
        ax.set_title(game, fontsize=9)
        ax.tick_params(labelsize=7)
    for row in axes:
        row[0].set_ylabel("Return", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Frames (M)", fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(1, len(handles)))
    fig.suptitle("PPO Atari learning curves: three trials and paper final score", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    grid_path = os.path.join(out_dir, "atari_49_learning_curves.png")
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    print(f"wrote 49 curves in {curves_dir}")
    print(f"wrote {grid_path}")
    write_report(runs, out_dir)


# Parse command line params
def parse_args():
    defaults = Args()
    parser = argparse.ArgumentParser(
        description="PPO paper Atari reproduction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--game", default=defaults.game, help='paper game name, ALE id, or "all"')
    parser.add_argument("--seed", type=int, default=None, help="one trial; defaults to 0")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="explicit trial seeds")
    parser.add_argument("--plot", action="store_true", help="write all curves and the Table 6 report")
    parser.add_argument("--out-dir", default="figures/atari")
    for name, kind in (
        ("total_timesteps", int),
        ("num_envs", int),
        ("num_steps", int),
        ("update_epochs", int),
        ("minibatch_size", int),
        ("learning_rate", float),
        ("gamma", float),
        ("gae_lambda", float),
        ("clip_coef", float),
        ("vf_coef", float),
        ("ent_coef", float),
        ("max_grad_norm", float),
        ("log_dir", str),
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=getattr(defaults, name))
    parser.add_argument("--cpu", action="store_true")
    parsed = parser.parse_args()
    config = {
        key: getattr(parsed, key)
        for key in asdict(defaults)
        if key not in {"game", "seed", "cuda"}
    }
    return parsed, config


# Entry point
def main():
    parsed, config = parse_args()
    log_dir = parsed.log_dir or default_log_dir()
    if parsed.plot:
        plot_results(log_dir, parsed.out_dir)
        return

    games = ATARI_49_GAMES if parsed.game.lower() == "all" else [parsed.game]
    if parsed.seeds is not None:
        seeds = parsed.seeds
    elif parsed.seed is not None:
        seeds = [parsed.seed]
    elif parsed.game.lower() == "all":
        seeds = [0, 1, 2]
    else:
        seeds = [0]

    total = len(games) * len(seeds)
    for index, (game, seed) in enumerate(
        ((game, seed) for game in games for seed in seeds), start=1
    ):
        print(f"=== run {index}/{total}: {game}, seed {seed} ===")
        train(Args(game=game, seed=seed, cuda=not parsed.cpu, **config))


if __name__ == "__main__":
    main()
