import torch
from tensordict import TensorDict
from proof_mjlab.models import Teacher
from proof_mjlab.student import Student, hysteresis


def test_gate_memory():
    scores = torch.tensor([0.39, 0.5, 0.5, 0.61])
    previous = torch.tensor([True, False, True, False])
    assert hysteresis(scores, previous).tolist() == [False, False, True, True]


def test_fallback():
    torch.manual_seed(7)
    obs = TensorDict(
        {
            k: torch.randn(4, n)
            for k, n in zip(("actor", "current", "height"), (15, 3, 12))
        },
        batch_size=[4],
    )
    obs["mask"] = torch.zeros(4, 1)
    teacher = Teacher(
        obs,
        {"actor": ["actor", "current", "height"]},
        "actor",
        2,
        obs_normalization=True,
    ).eval()
    baseline = teacher(obs)
    obs["height"].normal_()
    torch.testing.assert_close(teacher(obs), baseline)
    obs["mask"].fill_(1)
    assert not torch.allclose(teacher(obs), baseline)
    model = Student(teacher)
    with torch.no_grad():
        model.gate[-1].weight.zero_()
        model.gate[-1].bias.fill_(-10)
    action, *_, opened = model(
        obs["actor"],
        obs["current"],
        torch.randn(4, 1, 48, 64),
        torch.zeros(4, 32),
        torch.ones(4, 1, dtype=torch.bool),
    )
    assert not opened.any()
    torch.testing.assert_close(action, baseline)
