import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from . import parkour
from .stones.env import (
    dog27_blind_ppo_runner_cfg,
    dog27_rough_blind_env_cfg,
    dog27_stones_vision_env_cfg,
)


def mask(env, probability, parkour=False):
    if not hasattr(env, "_proof_mask"):
        env._proof_mask = torch.ones(env.num_envs, 1, device=env.device)
    fresh = env.episode_length_buf[:, None] == 0
    sample = (torch.rand_like(env._proof_mask) >= probability).float()
    env._proof_mask = torch.where(fresh, sample, env._proof_mask)
    if parkour:
        from .terrains import PARKOUR
        from .terrains.task import selected

        return torch.where(selected(env, PARKOUR)[:, None], 1.0, env._proof_mask)
    return env._proof_mask


def config(args, *, preview=False):
    stones = args.terrain == "stones"
    cfg = dog27_stones_vision_env_cfg() if stones else dog27_rough_blind_env_cfg()
    if args.terrain == "parkour":
        from .terrains.task import configure

        configure(cfg, args.difficulty)
        if getattr(args, "rewards", None) not in (None, parkour.PROFILE):
            raise ValueError("Parkour only supports " + parkour.PROFILE)
        if not preview:
            parkour.configure(cfg, args.envs)
    if not stones and args.stage != "teacher":
        vision = dog27_stones_vision_env_cfg()
        cfg.scene.sensors += tuple(
            s for s in vision.scene.sensors if s.name == "front_depth"
        )
        cfg.observations["depth"] = vision.observations["depth"]
    if stones and args.stage == "teacher":
        cfg.scene.sensors = tuple(
            s for s in cfg.scene.sensors if s.name != "front_depth"
        )
        del cfg.observations["depth"]
    cfg.scene.num_envs = args.envs
    if getattr(args, "seed", None) is not None:
        cfg.seed = args.seed
        cfg.scene.terrain.terrain_generator.seed = args.seed
    groups = cfg.observations
    groups["current"] = deepcopy(groups["actor"])
    groups["current"].history_length = 0
    groups["height"] = ObservationGroupCfg(
        terms={"scan": deepcopy(groups["critic"].terms["height_scan"])}
    )
    groups["mask"] = ObservationGroupCfg(
        terms={
            "valid": ObservationTermCfg(
                func=mask,
                params={
                    "parkour": args.terrain == "parkour",
                    "probability": {"stones": 0.0, "rough": 0.5, "parkour": 0.4}[
                        args.terrain
                    ],
                },
            )
        }
    )
    if args.terrain == "parkour" and not preview:
        parkour.configure_policy(cfg, args.stage)
    if getattr(args, "student_fast", False):
        if args.stage != "student" or args.terrain != "parkour":
            raise ValueError("--student-fast requires V4.1 Parkour distillation")
        from .student_fast import configure as configure_fast_student

        configure_fast_student(cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["teacher", "student", "eval"])
    parser.add_argument(
        "--terrain",
        choices=["rough", "stones", "parkour"],
        help="Defaults to Parkour for V4.1 distillation/evaluation, otherwise Rough",
    )
    parser.add_argument(
        "--difficulty",
        type=float,
        help="Fixed parkour difficulty [0,1], disables curriculum",
    )
    parser.add_argument(
        "--rewards",
        choices=[parkour.PROFILE],
        help="Optional compatibility flag. Parkour always uses V4.1.",
    )
    parser.add_argument(
        "--seed", type=int, help="Seed for environment and terrain generation"
    )
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("logs/run"))
    parser.add_argument(
        "--fast-rough",
        action="store_true",
        help="Rough PPO with compact logs and partial reset guard",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Full same-task PPO checkpoint, iterations are additional",
    )
    parser.add_argument(
        "--compact-contacts",
        action="store_true",
        help="Use a pooled 32-contact budget per world on 4096-world optimized runs",
    )
    parser.add_argument(
        "--fast-parkour",
        action="store_true",
        help="4096-world Parkour Teacher/Student with guarded resets and njmax=640",
    )
    parser.add_argument(
        "--student-fast",
        action="store_true",
        help="Skip PPO rewards, critic and unused sensors for V4.1 distillation",
    )
    args = parser.parse_args()
    if args.rewards and args.terrain not in (None, "parkour"):
        parser.error("--rewards requires Parkour")
    if args.rewards:
        args.terrain = "parkour"
    if args.stage == "eval" and args.student:
        from .final_actions import FORMAT

        final = (
            torch.load(args.student, map_location="cpu", weights_only=True).get(
                "format"
            )
            == FORMAT
        )
        if final and args.terrain not in (None, "parkour"):
            parser.error("V4.1 final-action Student requires Parkour")
        if final:
            args.terrain = "parkour"
        elif args.terrain == "parkour":
            parser.error("Expected a V4.1 final-action Student checkpoint")
    if args.stage == "student" and args.checkpoint:
        if parkour.checkpoint_profile(args.checkpoint) == parkour.PROFILE:
            if args.terrain not in (None, "parkour"):
                parser.error("V4.1 Teacher requires Parkour final-action distillation")
            args.terrain = "parkour"
        elif args.terrain == "parkour":
            parser.error("V4.1 distillation requires a tagged V4.1 Teacher")
    args.terrain = args.terrain or "rough"
    if (
        args.terrain == "parkour"
        and args.resume
        and parkour.checkpoint_profile(args.resume) != parkour.PROFILE
    ):
        parser.error(
            "Parkour --resume requires V4.1. Transfer older actors with --checkpoint."
        )
    if args.fast_parkour and (
        args.stage not in ("teacher", "student")
        or args.terrain != "parkour"
        or args.envs != 4096
    ):
        parser.error(
            "--fast-parkour requires teacher/student --terrain parkour --envs 4096"
        )
    if args.compact_contacts and (
        not (args.fast_rough or args.fast_parkour) or args.envs != 4096
    ):
        parser.error(
            "--compact-contacts requires --fast-rough or --fast-parkour and --envs 4096"
        )
    if args.difficulty is not None and (
        args.terrain != "parkour" or not 0 <= args.difficulty <= 1
    ):
        parser.error("--difficulty requires parkour and a value in [0,1]")
    if (
        args.stage != "teacher"
        and not args.checkpoint
        and not (args.stage == "eval" and args.terrain == "parkour")
    ):
        parser.error("Student requires --checkpoint")
    if args.stage == "eval" and not args.student:
        parser.error("Evaluation requires --student")
    if min(args.iterations, args.envs) < 1:
        parser.error("envs and iterations must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume and (args.stage != "teacher" or args.checkpoint):
        parser.error("--resume requires teacher without --checkpoint")
    cfg = config(args)
    wrapper = RslRlVecEnvWrapper
    if args.fast_rough and (args.stage != "teacher" or args.terrain != "rough"):
        parser.error("--fast-rough requires teacher --terrain rough")
    if args.fast_rough or args.fast_parkour:
        from .guard import GuardedEnv

        wrapper = GuardedEnv
        cfg.sim.njmax = 640
    if args.fast_rough:
        cfg.curriculum["terrain_levels"].params["detailed_logs"] = False
    if args.compact_contacts:
        from .contact_budget import compact_contacts

        compact_contacts(cfg)
    env = wrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    try:
        if args.compact_contacts:
            import warp as wp

            env.overflow_flags = wp.to_torch(env.unwrapped.sim.wp_data.overflow)
            print("Contact pool:", env.unwrapped.sim.wp_data.naconmax, flush=True)
        if args.student_fast:
            from .student import distill
            from .student_fast import load_teacher

            distill(env, load_teacher(env, args.checkpoint), args)
            return
        if args.stage == "eval" and args.terrain == "parkour":
            from .student import evaluate

            evaluate(env, None, args)
            return
        agent = dog27_blind_ppo_runner_cfg()
        agent.actor.class_name = "proof_mjlab.models:Teacher"
        agent.obs_groups = {
            "actor": ("actor", "current", "height"),
            "critic": ("critic",),
        }
        options = asdict(agent)
        if args.fast_rough:
            options.update(
                save_interval=20, check_for_nan=False
            )  # GuardedEnv checks NaN and Inf in one pass.
        runner_cls = (
            parkour.ParkourRunner if args.terrain == "parkour" else MjlabOnPolicyRunner
        )
        runner = runner_cls(env, options, str(args.out), args.device)
        if args.resume:
            runner.load(str(args.resume), map_location=args.device)
            runner.current_learning_iteration += 1
        if args.checkpoint:
            runner.load(
                str(args.checkpoint),
                load_cfg={
                    "actor": True,
                    "critic": False,
                    "optimizer": False,
                    "iteration": False,
                    "rnd": False,
                },
                map_location=args.device,
            )
        if args.stage == "teacher":
            runner.learn(args.iterations)
        elif args.stage == "eval":
            from .student import evaluate

            evaluate(env, runner.alg.get_policy(), args)
        else:
            from .student import distill

            distill(env, runner.alg.get_policy(), args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
