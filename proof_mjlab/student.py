"""Online CNN-GRU distillation, including V4.1 final motor targets."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def hysteresis(score, previous):
    return score >= torch.where(previous, 0.4, 0.6)


class Student(nn.Module):
    def __init__(self, teacher, *, final=False, state=None):
        super().__init__()
        if state is None:
            self.prop = teacher.prop
            self.policy = (
                deepcopy(teacher.mlp).requires_grad_(True) if final else teacher.mlp
            )
            n = self.prop[0].in_features + teacher.current_dim
            norm = teacher.obs_normalizer
            self.register_buffer("mean", norm.mean[:n].clone())
            self.register_buffer("scale", (norm.std[:n] + norm.eps).clone())
        else:
            # No Teacher object, privileged observation or PPO runner at inference.
            def mlp(name, indices):
                layers = []
                for i in indices:
                    out_dim, in_dim = state[f"{name}.{i}.weight"].shape
                    layers.extend((nn.Linear(in_dim, out_dim), nn.ELU()))
                return nn.Sequential(*layers[:-1])

            self.prop = mlp("prop", (0, 2))
            self.policy = mlp("policy", (0, 2, 4, 6))
            self.register_buffer("mean", torch.empty_like(state["mean"]))
            self.register_buffer("scale", torch.empty_like(state["scale"]))
        self.camera = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2),
            nn.ELU(),
            nn.Conv2d(16, 32, 3, 2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
            nn.Linear(384, 64),
            nn.ELU(),
        )
        self.memory = nn.GRUCell(96, 32)
        self.variance = nn.Linear(128, 32)
        self.gate = nn.Sequential(nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 1))

        if state is not None:
            self.load_state_dict(state)

    def forward(self, history, current, depth, state, previous):
        x = (torch.cat((history, current), -1) - self.mean) / self.scale
        p = self.prop(x[:, : history.size(-1)])
        vision = self.camera(depth)
        mu = self.memory(torch.cat((p, vision), -1), state)
        lv = self.variance(torch.cat((p, vision, mu), -1).detach()).clamp(-8, 4)
        logits = self.gate(torch.cat((p, lv, mu), -1).detach())
        opened = hysteresis(logits.sigmoid(), previous)
        actions = self.policy(torch.cat((p, x[:, history.size(-1) :], mu * opened), -1))
        return actions, mu, lv, logits, opened


def distill(env, teacher, args):
    teacher.eval().requires_grad_(False)
    final = args.terrain == "parkour"
    if final:
        from .final_actions import FORMAT, TeacherTargets

        labels = TeacherTargets(env.unwrapped)
    start = 0
    resume = getattr(args, "student", None)
    if resume:
        data = torch.load(resume, map_location="cpu", weights_only=True)
        if final:
            from .final_actions import FORMAT

            if data.get("format") != FORMAT:
                raise ValueError("Expected final-action Student checkpoint")
            start = int(data.get("iteration", 0))
            model = Student(None, state=data["model"]).to(args.device)
        else:
            model = Student(teacher, final=final).to(args.device)
            model.load_state_dict(data)
            start = int(data.get("iteration", 0))
        print(f"resume student from {resume} iteration={start}", flush=True)
    else:
        model = Student(teacher, final=final).to(args.device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=3e-4
    )
    obs = env.get_observations()
    state = torch.zeros(args.envs, 32, device=args.device)
    opened = torch.zeros(args.envs, 1, dtype=torch.bool, device=args.device)
    for iteration in range(args.iterations):
        loss = 0.0
        valid = torch.rand_like(state[:, :1]) > 0.3
        for _ in range(24):
            if args.terrain == "parkour":
                valid = obs["mask"].bool()
            depth = torch.where(
                valid[:, :, None, None], obs["depth"], torch.ones_like(obs["depth"])
            )
            actions, mu, lv, logits, opened = model(
                obs["actor"].clone(), obs["current"].clone(), depth, state, opened
            )
            if final:
                target, label = labels.step(teacher, obs, valid)
                # Balance the two normalized actuator groups despite their different sizes.
                action_loss = 0.5 * (
                    F.mse_loss(actions[:, :12], label[:, :12])
                    + F.mse_loss(actions[:, 12:], label[:, 12:])
                )
            else:
                p, c, target = teacher.features(obs)
                label = teacher.mlp(torch.cat((p, c, target * valid), -1))
                action_loss = F.mse_loss(actions, label)
            error = (target - mu).square()
            nll = 0.5 * (error.detach() * (-lv).exp() + lv)
            loss = (
                loss
                + (error * valid).mean()
                + nll.mean()
                + F.binary_cross_entropy_with_logits(logits, valid.float())
                + action_loss
            )
            with torch.no_grad():
                obs, _, done, _ = env.step(actions.detach())
            keep = ~done.bool().reshape(-1, 1)
            if final:
                labels.keep(keep)
            state = mu * keep
            opened = opened & keep
        state = state.detach()
        optimizer.zero_grad()
        loss = loss / 24
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        completed = start + iteration + 1
        print(f"student {completed} loss={loss.item():.5f}", flush=True)
        if completed % 100 == 0 or iteration + 1 == args.iterations:
            data = model.state_dict()
            if final:
                data = {"format": FORMAT, "model": data, "iteration": completed}
            torch.save(data, args.out / f"student_{completed}.pt")
            if getattr(args, "student_fast", False):
                from .student_fast import curriculum_log

                print(
                    f"student {completed} {curriculum_log(env.unwrapped)}", flush=True
                )


@torch.no_grad()
def evaluate(env, teacher, args):
    data = torch.load(args.student, map_location="cpu", weights_only=True)
    if teacher is None:
        from .final_actions import FORMAT

        if data.get("format") != FORMAT:
            raise ValueError("Expected final-action Student")
        model = Student(None, state=data["model"]).to(args.device)
    else:
        model = Student(teacher.eval()).to(args.device)
        model.load_state_dict(data)
    model.eval()
    obs = env.get_observations()
    state = torch.zeros(args.envs, 32, device=args.device)
    opened = torch.zeros(args.envs, 1, dtype=torch.bool, device=args.device)
    stats = torch.zeros(3, device=args.device)
    for _ in range(args.iterations):
        depth = torch.ones_like(obs["depth"]) if args.blind else obs["depth"]
        action, state, _, _, opened = model(
            obs["actor"], obs["current"], depth, state, opened
        )
        obs, reward, done, _ = env.step(action)
        stats += torch.stack(
            (reward.mean(), opened.float().mean(), done.float().mean())
        )
        keep = ~done.bool().reshape(-1, 1)
        state *= keep
        opened &= keep
    reward, gate, resets = (stats / args.iterations).tolist()
    print(f"mean_step_reward={reward:.5f} gate_open={gate:.3f} reset_rate={resets:.3f}")
