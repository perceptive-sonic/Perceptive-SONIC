#!/usr/bin/env python3

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#  limitations under the License.
#
# File: - scripts/perceptive_sonic/export_student_onnx.py
# Description:
#     Export a trained Depth Student policy to the onboard ONNX interface.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Export a trained Depth Student policy to the onboard ONNX interface.

Inputs are proprio [B, 930], encoder_obs [B, 1751], and depth [B, 10, 18, 32].
The output is the 29-joint action in Isaac Lab joint order. G1, teleop,
and SMPL motion encoders share the same frozen SONIC decoder.
"""

from __future__ import annotations

import argparse
import io
import os
import pickle
import sys
import types
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ONNX encoder input layout shared with the onboard observation config.
SONIC_TOKENIZER_LAYOUT: list[tuple[str, tuple[int, ...]]] = [
    ("encoder_index", (4,)),
    ("command_multi_future_nonflat", (10, 58)),
    ("motion_anchor_ori_b_mf_nonflat", (10, 6)),
    ("command_multi_future_lower_body", (240,)),
    ("vr_3point_local_target", (9,)),
    ("vr_3point_local_orn_target", (12,)),
    ("motion_anchor_ori_b", (6,)),
    ("smpl_joints_multi_future_local_nonflat", (10, 72)),
    ("smpl_root_ori_b_multi_future", (10, 6)),
    ("joint_pos_multi_future_wrist_for_smpl", (10, 6)),
]
ENCODER_OBS_DIM = int(sum(int(torch.tensor(dims).prod().item()) for _, dims in SONIC_TOKENIZER_LAYOUT))
INTENT_G1_MOTION_REF_DIM = 640  # command(580) + ori(60); Intent does not use it on PosTrack
ENCODER_NAMES = ("g1", "teleop", "smpl")


def _default_sonic_release() -> Path:
    env = os.environ.get("SONIC_RELEASE_CKPT") or os.environ.get(
        "PERCEPTIVE_SONIC_CHECKPOINT"
    )
    if env:
        return Path(env).expanduser()
    gear = os.environ.get("GEAR_SONIC_ROOT")
    if gear:
        root = Path(gear).expanduser()
        downloaded = root / "sonic_release/last.pt"
        if downloaded.is_file():
            return downloaded
        return root / "models/gear_sonic_official/sonic_release/last.pt"
    return Path.home() / (
        "humanoid/GRAIL/imports/SONIC/models/gear_sonic_official/sonic_release/last.pt"
    )


def _make_module(name: str) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__dict__["__path__"] = []
    sys.modules[name] = mod
    return mod


class _Any:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, (tuple, list)) and len(state) == 2 and isinstance(state[0], dict):
            self.__dict__.update(state[0])
            if isinstance(state[1], dict):
                self.__dict__.update(state[1])
        else:
            self._state = state


def _load_sonic_release_state(path: Path) -> dict[str, Any]:
    """Load policy_state_dict from sonic_release without TRL deps."""

    for root, subs in {
        "trl": ["trainer", "trainer.utils", "trainer.ppo_trainer", "trainer.ppo_config", "extras"],
        "transformers": ["trainer", "training_args"],
        "accelerate": ["utils", "utils.dataclasses"],
    }.items():
        _make_module(root)
        parts: list[str] = []
        for sub in subs:
            parts = sub.split(".")
            name = root
            for part in parts:
                name = f"{name}.{part}"
                mod = _make_module(name)
                for cls in ("OnlineTrainerState", "TrainerState", "TrainingArguments", "PPOConfig"):
                    if not hasattr(mod, cls):
                        setattr(mod, cls, type(cls, (_Any,), {}))

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        zf = zipfile.ZipFile(path)
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name.rsplit("/", 1)[0] + "/"

        class Loader(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith("torch") or module in (
                    "collections",
                    "copyreg",
                    "torch._utils",
                    "torch.storage",
                    "numpy",
                    "numpy.core.multiarray",
                ):
                    try:
                        return super().find_class(module, name)
                    except Exception:
                        pass
                mod = _make_module(module)
                if not hasattr(mod, name):
                    setattr(mod, name, type(name, (_Any,), {}))
                return getattr(mod, name)

            def persistent_load(self, pid):
                typ, storage_type, key, location, numel = pid
                assert typ == "storage"
                raw = zf.read(f"{prefix}data/{key}")
                return storage_type.from_buffer(raw, byte_order="native")

        obj = Loader(io.BytesIO(zf.read(pkl_name))).load()

    if isinstance(obj, dict):
        for key in ("policy_state_dict", "actor_model_state_dict", "model_state_dict", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    for key in ("policy_state_dict", "actor_model_state_dict", "model_state_dict"):
        value = getattr(obj, key, None)
        if isinstance(value, dict):
            return value
    raise RuntimeError(f"Cannot find state_dict in {path}")


def extract_teleop_weights(sonic_release: Path) -> OrderedDict[str, torch.Tensor]:
    state = _load_sonic_release_state(sonic_release)
    teleop = OrderedDict()
    for key, value in state.items():
        if "encoders.teleop." not in key or not torch.is_tensor(value):
            continue
        idx = key.index("encoders.teleop.")
        # Training ckpt prefix remains student_module.*
        teleop["student_module.sonic.sonic." + key[idx:]] = value.detach().cpu().float()
        teleop["actor_module.sonic.sonic." + key[idx:]] = value.detach().cpu().float()
    if not teleop:
        raise RuntimeError(f"No teleop encoder weights in {sonic_release}")
    return teleop


def _patch_policy_cfg_for_multimode(policy_cfg: dict[str, Any]) -> dict[str, Any]:
    """Expand deploy-time SONIC tokenizer + teleop encoder; keep Intent dims."""

    policy_cfg = dict(policy_cfg)
    motion_ref_dims = dict(policy_cfg.get("motion_ref_dims") or {})
    for name, dims in SONIC_TOKENIZER_LAYOUT:
        motion_ref_dims[name] = tuple(dims)
    policy_cfg["motion_ref_dims"] = motion_ref_dims
    # Full tokenizer order for UniversalTokenModule.parse_tokenizer_obs.
    policy_cfg["motion_ref_names"] = [name for name, _ in SONIC_TOKENIZER_LAYOUT]
    # Intent still reports the training G1 motion-ref width (unused on PosTrack).
    policy_cfg["intent_use_motion_ref"] = True

    sonic_cfg = dict(policy_cfg["sonic_module_cfg"])
    sonic_cfg["encoder_sample_probs"] = OrderedDict(
        (("g1", 1.0), ("teleop", 1.0), ("smpl", 1.0))
    )
    encoders = dict(sonic_cfg.get("encoders") or {})
    if "teleop" not in encoders:
        encoders["teleop"] = {
            "inputs": [
                "command_multi_future_lower_body",
                "vr_3point_local_target",
                "vr_3point_local_orn_target",
                "motion_anchor_ori_b",
            ],
            "params": {
                "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                "input_dim": None,
                "output_dim": None,
                "num_input_temporal_dims": None,
                "num_output_temporal_dims": 2,
                "module_config_dict": {
                    "layer_config": {
                        "type": "MLP",
                        "hidden_dims": [2048, 1024, 512, 512],
                        "activation": "SiLU",
                    }
                },
            },
        }
    # Preserve insertion order matching encoder_index: g1, teleop, smpl.
    ordered_encoders = OrderedDict()
    for name in ENCODER_NAMES:
        if name not in encoders:
            raise KeyError(f"sonic_module_cfg.encoders missing '{name}'")
        ordered_encoders[name] = encoders[name]
    for name, cfg in encoders.items():
        if name not in ordered_encoders:
            ordered_encoders[name] = cfg
    sonic_cfg["encoders"] = ordered_encoders
    policy_cfg["sonic_module_cfg"] = sonic_cfg
    return policy_cfg


def _ensure_rsl_rl_path(repo_root: Path) -> None:
    rsl_root = str(repo_root / "rsl_rl")
    if rsl_root not in sys.path:
        sys.path.insert(0, rsl_root)


def _load_policy(
    checkpoint: Path,
    repo_root: Path,
    device: torch.device,
    sonic_release: Path | None,
):
    _ensure_rsl_rl_path(repo_root)
    from rsl_rl.modules.perceptive_sonic_student import PerceptiveSonicStudentPolicy
    from rsl_rl.modules.perceptive_sonic_student.utils import resolve_student_obs_cfg

    with (checkpoint.parent / "params" / "agent.yaml").open(encoding="utf-8") as f:
        agent: dict[str, Any] = yaml.load(f, Loader=yaml.FullLoader)
    policy_cfg = _patch_policy_cfg_for_multimode(dict(agent["policy"]))
    # PPO-only privileged targets/decoders are not deployment observations.
    policy_cfg["perceptive_obs_groups"] = {
        k: v for k, v in policy_cfg["perceptive_obs_groups"].items()
        if k not in ("foot_scans", "proprio_velocity_target")
    }
    policy_cfg.update(enable_foot_patch_recon=False, foot_recon_target="patch",
                      enable_proprio_velocity_prediction=False,
                      enable_action_conditioned_prediction=False)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model_state = state.get("model_state_dict", state)
    cnn_weight = next((v for k, v in model_state.items() if k.endswith("depth_encoder.cnn.0.weight")), None)
    if cnn_weight is not None:
        channels = int(cnn_weight.shape[1])
        if channels > 1 and not any("depth_encoder.temporal" in k or "depth_encoder.time_pos" in k for k in model_state):
            policy_cfg["depth_temporal_attention"] = False
            policy_cfg["depth_in_channels"] = channels
    depth_frames = int(policy_cfg.get("depth_in_channels", 5))
    grouped = {
        "policy": torch.zeros(1, 930, device=device),
        "proprio_seq": torch.zeros(1, 930, device=device),
        "motion_ref": torch.zeros(1, ENCODER_OBS_DIM, device=device),
        "perception": torch.zeros(1, depth_frames, 18, 32, device=device),
    }
    perceptive_cfg = resolve_student_obs_cfg(policy_cfg, {"observations": grouped})
    # Keep Intent adaptor width at the training G1 motion-ref size.
    perceptive_cfg["adaptor_motion_ref_dim"] = INTENT_G1_MOTION_REF_DIM
    ignored = {
        "class_name", "perceptive_obs_groups", "motion_ref_names", "motion_ref_dims",
        "sequence_center_index", "proprio_term_dims", "sonic_checkpoint",
        "actor_obs_normalization", "critic_obs_normalization", "state_dependent_std",
        "resume_std_reset", "resume_std_reset_threshold", "resume_noise_std",
        "num_joint_actions", "init_noise_std", "noise_std_type", "actor_hidden_dims",
        "critic_hidden_dims", "activation", "residual_mode", "architecture",
        "train_action_std", "max_noise_std", "min_noise_std", "depth_shape",
        "teacher_checkpoint", "teacher_run_dir", "history_skip_frames",
        "intent_use_motion_ref",
    }
    ctor_cfg = {k: v for k, v in policy_cfg.items() if k not in ignored}
    policy = PerceptiveSonicStudentPolicy(
        num_actor_obs=930,
        num_actions=29,
        perceptive_obs_cfg=dict(perceptive_cfg),
        perceptive_obs_groups=dict(policy_cfg["perceptive_obs_groups"]),
        sonic_module_cfg=ctor_cfg.pop("sonic_module_cfg"),
        num_joint_actions=29,
        **ctor_cfg,
    ).to(device).eval()

    load_result = policy.load_state_dict(model_state, strict=False)
    # The custom loader returns bool: explicitly verify every deployed tensor,
    # accepting PPO's actor_module alias but never random missing actor weights.
    for key, value in policy.student_module.state_dict().items():
        if key.startswith("sonic."):
            continue  # SONIC is loaded by its dedicated loader above.
        source = model_state.get("student_module." + key, model_state.get("actor_module." + key))
        if source is None or source.shape != value.shape or not torch.equal(source.to(value.device), value):
            raise RuntimeError(f"Deployment weight not loaded exactly: {key}")
    if load_result is False:
        raise RuntimeError("Student checkpoint contains no loadable policy weights")
    release_path = sonic_release if sonic_release is not None else _default_sonic_release()
    teleop_weights = extract_teleop_weights(release_path)
    # Inject into the nested SONIC module directly so custom policy.load_state_dict
    # aliasing cannot drop teleop keys.
    sonic_sd = OrderedDict()
    for key, value in teleop_weights.items():
        if key.startswith("student_module.sonic.sonic.encoders.teleop."):
            sonic_sd[key[len("student_module.sonic.sonic.") :]] = value.to(device)
    policy.student_module.sonic.sonic.load_state_dict(sonic_sd, strict=False)
    print(f"loaded {len(sonic_sd)} teleop tensors from {release_path}")
    # Sanity: first Linear must be 2048x267 after inject.
    w0 = policy.student_module.sonic.sonic.encoders["teleop"].module[0].weight
    if tuple(w0.shape) != (2048, 267):
        raise RuntimeError(f"teleop first layer shape {tuple(w0.shape)} != (2048, 267)")

    # Freeze full SONIC including newly filled teleop.
    for param in policy.student_module.sonic.parameters():
        param.requires_grad_(False)
    policy.student_module.sonic.eval()
    return policy


class PerceptiveExportWrapper(nn.Module):
    """Multi-mode SONIC encode (soft mask) + frozen decode + Intent Δa."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.module = policy.student_module
        encoders = self.module.sonic.sonic.encoders
        encoders.encoder_sample_probs = OrderedDict((n, 1.0) for n in ENCODER_NAMES)

    def _encode_routed(self, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run all encoders then select with encoder_index (ONNX-friendly)."""

        backbone = self.module.sonic
        sonic = backbone.sonic
        sonic_input = backbone._prepare_sonic_input(input_data)
        batch_size, seq_len = sonic_input["actor_obs"].shape[:2]
        tokenizer_obs = sonic.parse_tokenizer_obs(sonic_input)
        frame_mask, _ = sonic._create_frame_and_token_masks(tokenizer_obs)

        if "encoder_index" not in tokenizer_obs:
            raise KeyError("encoder_obs must include encoder_index for mode routing")
        index = tokenizer_obs["encoder_index"].reshape(batch_size * seq_len, -1).float()
        selected = None
        for i, name in enumerate(ENCODER_NAMES):
            latent = sonic.encode(
                name,
                tokenizer_obs,
                encoder_mask=None,
                no_quantization=True,
                frame_mask=frame_mask,
            )
            # (B*S, max_tokens, token_dim)
            flat = latent.reshape(batch_size * seq_len, sonic.max_num_tokens, sonic.token_dim)
            weighted = flat * index[:, i].reshape(batch_size * seq_len, 1, 1)
            selected = weighted if selected is None else selected + weighted
        assert selected is not None
        return selected.reshape(batch_size, seq_len, sonic.max_num_tokens, sonic.token_dim)

    def forward(
        self,
        proprio: torch.Tensor,
        encoder_obs: torch.Tensor,
        depth: torch.Tensor,
    ) -> torch.Tensor:
        batch = proprio.shape[0]
        if encoder_obs.shape[-1] != ENCODER_OBS_DIM:
            raise ValueError(
                f"encoder_obs last dim {encoder_obs.shape[-1]} != expected {ENCODER_OBS_DIM}"
            )
        input_data = {
            "actor_obs": proprio[:, :93].reshape(batch, 1, 93),
            "proprio_flat": proprio,
            "proprio_seq": proprio,
            "tokenizer": encoder_obs.reshape(batch, 1, ENCODER_OBS_DIM),
            "height_map": depth,
        }
        with torch.no_grad():
            h_ref = self._encode_routed(input_data)
            if h_ref.shape[1] > 1:
                center = self.module.sequence_center_index
                h_ref = h_ref[:, center : center + 1]
            a_sonic, _ = self.module._decode_baseline(h_ref, input_data)

        depth_tokens = self.module.depth_encoder(input_data["height_map"])
        proprio_hist = self.module._proprio_sequence(input_data["proprio_seq"])
        # Intent path unchanged: PosTrack proprio_only ignores motion_ref.
        residual = self.module.adaptor(
            a_sonic,
            h_ref,
            depth_tokens,
            proprio_hist,
            motion_ref=None,
        )
        delta_a = self.module.expand_delta_a(residual.reshape(batch, -1))
        return a_sonic + self.module.residual_scale * delta_a


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Perceptive SONIC Student checkpoint to ONNX"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Student .pt (must sit beside params/agent.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="ONNX path (default: <checkpoint directory>/depth_student.onnx)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Perceptive SONIC repository root (default: this repository)",
    )
    parser.add_argument(
        "--sonic-release",
        type=Path,
        default=None,
        help="Official sonic_release/last.pt for the teleop encoder "
        "(default: PERCEPTIVE_SONIC_CHECKPOINT or $GEAR_SONIC_ROOT)",
    )
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--static-batch", action="store_true", help="Export fixed batch=1 for robot deployment")
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint.parent / "params" / "agent.yaml").is_file():
        raise FileNotFoundError("checkpoint must sit beside params/agent.yaml")
    repo_root = args.repo_root.expanduser().resolve()
    if not (repo_root / "rsl_rl").is_dir():
        raise FileNotFoundError(f"missing rsl_rl under repo root: {repo_root}")
    if ENCODER_OBS_DIM != 1751:
        raise RuntimeError(f"internal layout error: ENCODER_OBS_DIM={ENCODER_OBS_DIM}")

    output = args.output
    if output is None:
        output = checkpoint.parent / "depth_student.onnx"
    else:
        output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if args.cpu else "cuda:0")
    policy = _load_policy(checkpoint, repo_root, device, args.sonic_release)
    wrapper = PerceptiveExportWrapper(policy).to(device).eval()
    inputs = (
        torch.zeros(1, 930, device=device),
        torch.zeros(1, ENCODER_OBS_DIM, device=device),
        torch.zeros(1, int(policy.student_module.depth_encoder.cnn[0].in_channels), 18, 32, device=device),
    )
    # Seed g1 mode one-hot so export traces a valid route.
    inputs[1][0, 0] = 1.0

    export_kwargs: dict[str, Any] = {
        "input_names": ["proprio", "encoder_obs", "depth"],
        "output_names": ["action"],
        "opset_version": args.opset,
        "dynamic_axes": {
            "proprio": {0: "batch"},
            "encoder_obs": {0: "batch"},
            "depth": {0: "batch"},
            "action": {0: "batch"},
        },
        "do_constant_folding": True,
    }
    if args.static_batch:
        export_kwargs.pop("dynamic_axes")
    # The dynamo exporter handles the depth encoder's adaptive pooling.
    try:
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, inputs, str(output), dynamo=True, **export_kwargs
            )
    except TypeError:
        with torch.inference_mode():
            torch.onnx.export(wrapper, inputs, str(output), **export_kwargs)
    external_data = output.with_name(output.name + ".data")
    if not external_data.is_file():
        raise RuntimeError(f"ONNX external data file missing: {external_data}")
    print(f"wrote {output} and {external_data}")


if __name__ == "__main__":
    main()
