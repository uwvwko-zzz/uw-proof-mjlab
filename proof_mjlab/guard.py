"""Isolate rare invalid simulation outputs before they reach PPO."""

import torch
from mjlab.rl import RslRlVecEnvWrapper


def invalid_rows(obs, rewards):
    bad = ~torch.isfinite(rewards)
    for x in obs.values():
        bad |= ~torch.isfinite(x.flatten(1)).all(1)
    return bad


class GuardedEnv(RslRlVecEnvWrapper):
    failures = 0

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        if hasattr(self, "overflow_flags"):
            from .contact_budget import check_overflow

            check_overflow(self.overflow_flags)
        ids = invalid_rows(obs, rewards).nonzero().flatten()
        if ids.numel():
            self.failures += ids.numel()
            print(
                f"Nonfinite reset step={self.env.common_step_counter} ids={ids[:16].tolist()} total={self.failures}",
                flush=True,
            )
            if (
                ids.numel() > max(1, self.num_envs // 100)
                or not torch.isfinite(actions).all()
            ):
                raise FloatingPointError(
                    "Widespread invalid output or nonfinite policy actions"
                )
            fresh, _ = self.env.reset(env_ids=ids)
            for key in obs.keys():
                obs[key][ids] = fresh[key][ids]
            dones[ids] = 1
            rewards[ids] = -200.0 * self.env.step_dt
            if "time_outs" in extras:
                extras["time_outs"][ids] = False
            if invalid_rows(obs, rewards).any():
                raise FloatingPointError("Nonfinite output after partial reset")
        return obs, rewards, dones, extras
