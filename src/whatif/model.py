"""The model: a small causal transformer that imagines several futures.

One token per frame, 40 in total. Each token holds what is known at that frame:
the person (history only), the robot (history and plan), and the time.

Two rules are built in, and both have tests:
1. Causal. The prediction at frame t can only use the robot up to frame t.
   People cannot react to a plan before the robot carries it out.
2. One dice roll per future. A single random vector is shared by the whole body
   and all frames, so each imagined future is one consistent story.
"""
import torch
from torch import nn

from .data import Batch
from .skeleton import N_POINTS, visible_mask
from .toy import DT, FUTURE, HISTORY, STEPS


class ReactionModel(nn.Module):
    def __init__(self, inputs="body", use_plan=True, width=64, layers=2, heads=4, noise=16):
        super().__init__()
        self.config = dict(inputs=inputs, use_plan=use_plan, width=width,
                           layers=layers, heads=heads, noise=noise)
        self.use_plan, self.noise = use_plan, noise
        self.register_buffer("visible", torch.tensor(visible_mask(inputs))[:, None])
        self.register_buffer("mean_body", torch.zeros(N_POINTS, 3))
        self.register_buffer("scale_body", torch.ones(N_POINTS, 3))

        def small_net(n_in):
            return nn.Sequential(nn.Linear(n_in, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

        self.person_in = small_net(4 + N_POINTS * 3)
        self.robot_in = small_net(6)
        self.noise_in = nn.Linear(noise, width)
        self.time = nn.Parameter(torch.randn(STEPS, width) * 0.5)
        self.person_unknown = nn.Parameter(torch.zeros(width))
        self.robot_unknown = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.net = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 + N_POINTS * 3))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        nn.init.normal_(self.noise_in.weight, std=0.02)  # start quiet, get louder if useful
        self.register_buffer("causal", torch.triu(torch.ones(STEPS, STEPS, dtype=torch.bool), 1))

    def learn_scale(self, body):
        """Bring every body coordinate to a similar size.

        A turning head moves the face by about 10 cm while the robot is metres
        away. Without this the model hardly notices the head at all.
        """
        self.mean_body.copy_(body.mean((0, 1)))
        self.scale_body.copy_(body.std((0, 1)).clamp(min=0.02))

    def forward(self, batch: Batch, z: torch.Tensor):
        """z: (B, noise). Returns path (B, 30, 2) and body (B, 30, 23, 3)."""
        b = len(batch)
        root, robot = batch.root[:, :HISTORY], batch.robot
        root_vel = torch.diff(root, dim=1, prepend=root[:, :1]) / DT
        seen = (batch.body[:, :HISTORY] - self.mean_body) / self.scale_body * self.visible
        person = self.person_in(torch.cat([root, root_vel, seen.flatten(2)], -1))
        person = torch.cat([person, self.person_unknown.expand(b, FUTURE, -1)], 1)

        # Where the robot would be, seen from someone who keeps walking as they were.
        # Reactions depend on how close the robot will pass, so give the model that gap.
        keep_going = (root[:, -1] - root[:, -4]) / (3 * DT)
        ahead = torch.arange(1, FUTURE + 1, device=root.device)[None, :, None] * DT
        gap = robot - torch.cat([root, root[:, -1:] + keep_going[:, None] * ahead], 1)

        robot_vel = torch.diff(robot, dim=1, prepend=robot[:, :1]) / DT
        robot_tok = self.robot_in(torch.cat([robot / 3, robot_vel, gap / 2], -1))
        if not self.use_plan:
            robot_tok = torch.cat([robot_tok[:, :HISTORY],
                                   self.robot_unknown.expand(b, FUTURE, -1)], 1)

        h = person + robot_tok + self.time + self.noise_in(z)[:, None]
        h = self.out(self.net(h, mask=self.causal)[:, HISTORY:])

        # Start from "keep walking the same way" and learn the correction.
        path = torch.cumsum((keep_going[:, None] + h[..., :2]) * DT, 1)
        body = self.mean_body + h[..., 2:].reshape(b, FUTURE, N_POINTS, 3)
        return path, body

    def imagine(self, batch: Batch, samples: int, z=None):
        """Several futures per scene: path (M, B, 30, 2), body (M, B, 30, 23, 3).

        Pass the same z for two plans to compare them with the same dice roll.
        """
        b = len(batch)
        if z is None:
            z = torch.randn(samples, b, self.noise, device=batch.root.device)
        rep = Batch(*(x.repeat(samples, *[1] * (x.dim() - 1))
                      for x in (batch.root, batch.body, batch.robot)))
        path, body = self(rep, z.reshape(samples * b, -1))
        return path.view(samples, b, *path.shape[1:]), body.view(samples, b, *body.shape[1:])


def save(model: ReactionModel, path):
    torch.save({"config": model.config, "weights": model.state_dict()}, path)


def load(path, device="cpu") -> ReactionModel:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = ReactionModel(**saved["config"]).to(device)
    model.load_state_dict(saved["weights"])
    return model.eval()


def constant_velocity(batch: Batch):
    """The baseline to beat: everyone keeps walking exactly as they were."""
    root = batch.root[:, :HISTORY]
    v = (root[:, -1] - root[:, -4]) / 3
    return (v[:, None] * torch.arange(1, FUTURE + 1, device=v.device)[None, :, None])[None]


def would_pass_close(batch: Batch, metres=1.5) -> torch.Tensor:
    """Would the robot's plan bring it this close if the person kept walking as they were? Shape (N,).

    What the person really did next is not used. Picking scenes by that would pick by the answer.
    """
    return ((batch.robot[:, HISTORY:] - constant_velocity(batch)[0]).norm(dim=-1).min(1).values < metres)
