"""ACT policy from a LeRobot checkpoint, trained on a robospec set (see robospec/data/build_set.py).

Environment variables:
  ROBOSPEC_ACT_CKPT   checkpoint dir (.../checkpoints/<step>/pretrained_model), required unless passed to ACT()
  ROBOSPEC_DEVICE     cpu (default; Isaac needs the laptop GPU) or cuda (warms the model up once at load)
  ROBOSPEC_BASE_CMD   wheels (default): send the legacy 20-D command, unsmoothed, as the demos were driven
                      body: send 19-D [vx, vy, wz], which the evaluator smooths
  ROBOSPEC_ACT_STEPS  actions run per model call (default: the checkpoint's n_action_steps); lower replans more often
  ROBOSPEC_ACT_ENSEMBLE  temporal ensembling coefficient (e.g. 0.01): model runs every step and blends overlapping
                      chunks; overrides ROBOSPEC_ACT_STEPS
Runs in the LeRobot env (needs torch + lerobot + grpcio), not the Isaac env.
"""
import os

import numpy as np
import torch

from robospec.galbot import ARM_JOINTS, JOINT_NAMES, body_to_wheels
from robospec.policies.base import Policy

CAMS = {"head": "first_person_camera_rgb", "left_wrist": "left_hand_camera_rgb",
        "right_wrist": "right_hand_camera_rgb"}
TASK = "open the chamber lid"


def to_batch(obs: dict) -> dict:
    """Evaluator obs -> LeRobot observation, same layout as the training set."""
    batch = {f"observation.images.{k}": obs[c] for k, c in CAMS.items()}
    # Arm joints relative to default (as the evaluator sends) + absolute driven gripper joints.
    batch["observation.state"] = np.concatenate([obs["joint_pos"][ARM_JOINTS], obs["gripper_pos"]]).astype(np.float32)
    return batch


def to_command(action: np.ndarray, wheels: bool) -> np.ndarray:
    """19-D model action -> evaluator action (unit quaternions; base as wheels or body velocity)."""
    a = action.astype(np.float32).copy()
    for s in (slice(3, 7), slice(10, 14)):
        a[s] /= max(np.linalg.norm(a[s]), 1e-6)
    if not wheels:
        return a
    return np.concatenate([a[:16], body_to_wheels(a[16:19][None])[0]]).astype(np.float32)


class ACT(Policy):
    def __init__(self, ckpt: str | None = None, device: str | None = None, ensemble: float | None = None):
        """device, ensemble: override ROBOSPEC_DEVICE and ROBOSPEC_ACT_ENSEMBLE."""
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.utils import prepare_observation_for_inference
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action

        ckpt = ckpt or os.environ["ROBOSPEC_ACT_CKPT"]
        self.device = torch.device(device or os.environ.get("ROBOSPEC_DEVICE", "cpu"))
        self.wheels = os.environ.get("ROBOSPEC_BASE_CMD", "wheels") == "wheels"
        config = PreTrainedConfig.from_pretrained(ckpt)
        # No ImageNet backbone download: the checkpoint's own weights replace it anyway, and the policy runs offline.
        config.pretrained_backbone_weights = None
        config.device = str(self.device)
        ensemble = ensemble if ensemble is not None else os.environ.get("ROBOSPEC_ACT_ENSEMBLE")
        if ensemble:
            config.temporal_ensemble_coeff, config.n_action_steps = float(ensemble), 1
        elif os.environ.get("ROBOSPEC_ACT_STEPS"):
            config.n_action_steps = int(os.environ["ROBOSPEC_ACT_STEPS"])
        if not 1 <= config.n_action_steps <= config.chunk_size:
            raise ValueError(f"ROBOSPEC_ACT_STEPS must be in [1, {config.chunk_size}]")
        self.policy = ACTPolicy.from_pretrained(ckpt, config=config).eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": str(self.device)}})
        self._prepare = prepare_observation_for_inference
        self._to_transition, self._to_action = policy_output_to_transition, transition_to_policy_action
        print(f"[act] {ckpt} on {self.device}, chunk {config.chunk_size}, executes {config.n_action_steps} steps, "
              f"ensemble {config.temporal_ensemble_coeff}, "
              f"base as {'wheels (20-D)' if self.wheels else 'body velocity (19-D)'}", flush=True)
        if self.device.type == "cuda":
            self._warm_up(config)

    def _warm_up(self, config) -> None:
        """One call on dummy obs so GPU memory is claimed before the episode
        (a first GPU call mid-episode blanked the laptop's sim cameras)."""
        obs = {c: np.zeros((*config.input_features[f"observation.images.{k}"].shape[1:], 3), np.uint8)
               for k, c in CAMS.items()}
        obs["joint_pos"], obs["gripper_pos"] = np.zeros(len(JOINT_NAMES), np.float32), np.zeros(2, np.float32)
        self.act([obs])
        torch.cuda.synchronize()
        self.policy.reset()

    def reset(self, env_index: int) -> None:
        self.policy.reset()  # drops the queued action chunk

    @torch.inference_mode()
    def act(self, observations: list[dict]) -> np.ndarray:
        if len(observations) != 1:
            raise ValueError("ACT wrapper keeps one action queue; run the evaluator with num_envs=1")
        batch = self.pre(self._prepare(to_batch(observations[0]), self.device, task=TASK))
        action = self.post(self._to_action(self._to_transition(self.policy.select_action(batch))))
        return to_command(action[0].float().cpu().numpy(), self.wheels)[None]
