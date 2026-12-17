from types import SimpleNamespace

import pytest
import torch
from mjlab.rl import RslRlVecEnvWrapper

from proof_mjlab.guard import GuardedEnv


def test_partial_reset(monkeypatch):
    obs = {"actor": torch.tensor([[1.0], [torch.nan]]), "critic": torch.ones(2, 4)}
    rewards = torch.tensor([2.0, torch.inf])
    dones = torch.zeros(2, dtype=torch.long)
    extras = {"time_outs": torch.tensor([False, True])}

    def reset(env_ids):
        assert env_ids.tolist() == [1]
        return {k: torch.zeros_like(v) for k, v in obs.items()}, {}

    env = object.__new__(GuardedEnv)
    env.num_envs = 2
    env.env = SimpleNamespace(reset=reset, step_dt=0.02, common_step_counter=1)
    monkeypatch.setattr(
        RslRlVecEnvWrapper, "step", lambda *a: (obs, rewards, dones, extras)
    )
    env.step(torch.zeros(2, 16))
    assert obs["actor"].tolist() == [[1.0], [0.0]]
    assert rewards.tolist() == [2.0, -4.0]
    assert dones.tolist() == [0, 1]
    assert not extras["time_outs"].any()
    obs["actor"][:] = torch.nan
    with pytest.raises(FloatingPointError):
        env.step(torch.zeros(2, 16))


def test_overflow_guard():
    from proof_mjlab.contact_budget import check_overflow

    check_overflow(torch.zeros(4096, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="capacity"):
        check_overflow(torch.tensor([0, 2, 0], dtype=torch.int32))
