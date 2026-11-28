# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Online Student distillation from Teacher actions and perception features.

The Student executes on collected states; the Teacher supplies residual-action
means and optional feature targets. Fresh rollout samples are cleared after
each update.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim


class PerceptiveSonicStudentBC:
    """On-policy Student←Teacher μ BC (depth Student, frozen Teacher labels)."""

    def __init__(
        self,
        student_policy,
        teacher_policy,
        *,
        learning_rate: float = 1.0e-3,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 4,
        loss_type: str = "huber",
        huber_delta: float = 1.0,
        max_grad_norm: float = 1.0,
        token_loss_coef: float = 0.0,
        token_loss_type: str | None = None,
        ctx_loss_coef: float = 0.0,
        ctx_loss_type: str | None = None,
        ctx_target_field: str = "ctx",
        query_loss_coef: float = 0.0,
        query_loss_type: str | None = None,
        device: str = "cpu",
        multi_gpu_cfg: dict | None = None,
        **kwargs,
    ):
        # Accept obsolete configuration keys when loading older checkpoints.
        for dead in ("dagger_replay", "lookback_steps"):
            kwargs.pop(dead, None)
        if kwargs:
            print(f"[INFO] Ignoring unused StudentBC kwargs: {sorted(kwargs)}")

        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = int(multi_gpu_cfg["global_rank"])
            self.gpu_world_size = int(multi_gpu_cfg["world_size"])
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1
        self.student = student_policy
        self.teacher = teacher_policy
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.student.to(self.device)
        self.teacher.to(self.device)
        # Runner / OnPolicyRunner expect ``alg.policy`` = residual actor for env step.
        self.policy = self.student

        self.optimizer = optim.Adam(
            list(self.student.trainable_parameters()), lr=learning_rate
        )
        self.learning_rate = float(learning_rate)
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.max_grad_norm = float(max_grad_norm)
        self.huber_delta = float(huber_delta)
        self.token_loss_coef = float(token_loss_coef)
        self.ctx_loss_coef = float(ctx_loss_coef)
        self.ctx_target_field = str(ctx_target_field)
        if self.ctx_target_field not in ("ctx", "pre_trunk"):
            raise ValueError("ctx_target_field must be ctx or pre_trunk")
        self.query_loss_coef = float(query_loss_coef)
        # Lazy Linear(embed → 2·token_dim) for proprioQ → FootQ align; not in deploy.
        # It is algorithm-owned (rather than part of the deployable Student), so
        # runner checkpoints explicitly persist it via ``query_align_state_dict``.
        self.query_align_proj: nn.Linear | None = None
        self._query_align_warned = False

        loss_type = str(loss_type).strip().lower()
        if loss_type == "mse":
            self.loss_fn = nn.functional.mse_loss
            self._loss_kwargs: dict[str, Any] = {}
        elif loss_type == "huber":
            self.loss_fn = nn.functional.huber_loss
            self._loss_kwargs = {"delta": self.huber_delta}
        else:
            raise ValueError(f"Unknown loss_type={loss_type!r} (expected mse|huber)")

        # Token / ctx / query aux default to the same family as Δa loss unless overridden.
        tok_type = str(token_loss_type or loss_type).strip().lower()
        self.token_loss_fn, self._token_loss_kwargs = self._resolve_aux_loss(tok_type)
        ctx_type = str(ctx_loss_type or loss_type).strip().lower()
        self.ctx_loss_fn, self._ctx_loss_kwargs = self._resolve_aux_loss(ctx_type)
        query_type = str(query_loss_type or loss_type).strip().lower()
        self.query_loss_fn, self._query_loss_kwargs = self._resolve_aux_loss(query_type)

        self.storage: dict[str, list[torch.Tensor]] | None = None
        self.transition: dict[str, torch.Tensor] = {}
        self.num_updates = 0
        self.rnd = None
        self.num_envs = 0

        self._collect_total = 0
        self._collect_valid = 0
        self._collect_hard = 0
        self._collect_timeout = 0
        # Teacher quality on Student near-fall corridor / hard-term frames.
        self._near_fall_count = 0
        self._near_fall_mu_abs = 0.0
        self._near_fall_e_st = 0.0
        self._hard_mu_abs = 0.0
        self._hard_e_st = 0.0
        self._hard_quality_count = 0
        self._teacher_ctrl_count = 0
        self._joint_actions: torch.Tensor | None = None
        self._logged_a_sonic_align = False

    def _resolve_aux_loss(self, loss_type: str):
        if loss_type == "mse":
            return nn.functional.mse_loss, {}
        if loss_type == "huber":
            return nn.functional.huber_loss, {"delta": self.huber_delta}
        raise ValueError(f"Unknown aux loss_type={loss_type!r} (expected mse|huber)")

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        action_dim: int,
        *,
        lookback_steps: int = 0,
    ):
        """Allocate on-policy lists. ``lookback_steps`` is accepted but ignored (V1)."""
        del num_transitions_per_env, action_dim
        if int(lookback_steps) > 0:
            print(
                "[INFO] StudentBC: lookback_steps ignored "
                f"(requested={lookback_steps}); V1 keeps pre-fall steps"
            )
        self.num_envs = int(num_envs)
        self.storage = {
            "student_obs": [],
            "teacher_mu": [],
            "teacher_tokens": [],
            "teacher_ctx": [],
            "teacher_query": [],
        }
        self._reset_collect_stats()

    def _reset_collect_stats(self) -> None:
        self._collect_total = 0
        self._collect_valid = 0
        self._collect_hard = 0
        self._collect_timeout = 0
        self._near_fall_count = 0
        self._near_fall_mu_abs = 0.0
        self._near_fall_e_st = 0.0
        self._hard_mu_abs = 0.0
        self._hard_e_st = 0.0
        self._hard_quality_count = 0
        self._teacher_ctrl_count = 0

    @staticmethod
    def _last_forward_dict(module) -> dict[str, Any] | None:
        if module is None:
            return None
        last = None
        if hasattr(module, "get_last_forward_output"):
            last = module.get_last_forward_output()
        if last is None:
            last = getattr(module, "_last_forward_output", None)
        return last if isinstance(last, dict) else None

    @classmethod
    def _teacher_forward_field(cls, teacher, key: str) -> torch.Tensor | None:
        """Pull a tensor from the frozen Teacher's last priv forward."""
        module = getattr(teacher, "actor_module", None)
        last = cls._last_forward_dict(module)
        if last is None:
            return None
        value = last.get(key)
        return value if torch.is_tensor(value) else None

    @classmethod
    def _student_forward_field(cls, student, *keys: str) -> torch.Tensor | None:
        """Pull a tensor from the Student's last depth forward (first hit)."""
        last = cls._last_forward_dict(student)
        if last is None:
            module = getattr(student, "student_module", None) or getattr(
                student, "actor_module", None
            )
            last = cls._last_forward_dict(module)
        if last is None:
            return None
        for key in keys:
            value = last.get(key)
            if torch.is_tensor(value):
                return value
        return None

    @classmethod
    def _teacher_terrain_tokens(cls, teacher) -> torch.Tensor | None:
        return cls._teacher_forward_field(teacher, "terrain_tokens")

    @classmethod
    def _student_terrain_tokens(cls, student) -> torch.Tensor | None:
        return cls._student_forward_field(student, "terrain_tokens", "depth_tokens")

    @classmethod
    def _teacher_ctx(cls, teacher) -> torch.Tensor | None:
        return cls._teacher_forward_field(teacher, "ctx")

    @classmethod
    def _student_ctx(cls, student) -> torch.Tensor | None:
        return cls._student_forward_field(student, "ctx")

    @classmethod
    def _teacher_query(cls, teacher) -> torch.Tensor | None:
        return cls._teacher_forward_field(teacher, "query")

    @classmethod
    def _student_query(cls, student) -> torch.Tensor | None:
        return cls._student_forward_field(student, "query")

    def _create_query_align_proj(
        self, in_features: int, out_features: int
    ) -> nn.Linear:
        """Create the non-deployment query alignment head and register it with Adam."""
        if self.query_align_proj is not None:
            if int(self.query_align_proj.in_features) != int(in_features) or int(
                self.query_align_proj.out_features
            ) != int(out_features):
                raise ValueError(
                    f"query_align_proj is Linear("
                    f"{self.query_align_proj.in_features}→{self.query_align_proj.out_features}) "
                    f"but need Linear({in_features}→{out_features})."
                )
            return self.query_align_proj
        self.query_align_proj = nn.Linear(in_features, out_features).to(self.device)
        self.optimizer.add_param_group(
            {
                "params": list(self.query_align_proj.parameters()),
                "lr": self.learning_rate,
            }
        )
        return self.query_align_proj

    def query_align_state_dict(self) -> dict[str, Any] | None:
        """Return the algorithm-owned FootQ alignment state for runner checkpoints."""
        if self.query_align_proj is None:
            return None
        return {
            "in_features": int(self.query_align_proj.in_features),
            "out_features": int(self.query_align_proj.out_features),
            "state_dict": self.query_align_proj.state_dict(),
        }

    def load_query_align_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore the FootQ alignment head *before* Adam state is loaded.

        This preserves Adam's parameter-group topology on a resumed Query-DAgger
        run.  Older checkpoints legitimately omit this state.
        """
        if state is None:
            return
        if not isinstance(state, dict):
            raise TypeError("query_align_proj_state_dict must be a dict or None")
        try:
            in_features = int(state["in_features"])
            out_features = int(state["out_features"])
            projection_state = state["state_dict"]
        except KeyError as exc:
            raise KeyError(
                f"Malformed query_align_proj_state_dict: missing {exc.args[0]}"
            ) from exc
        projection = self._create_query_align_proj(in_features, out_features)
        projection.load_state_dict(projection_state, strict=True)

    def _ensure_query_align_proj(
        self, student_q: torch.Tensor, teacher_q: torch.Tensor
    ) -> nn.Linear | None:
        """Build Linear(E → 2·D) mapping Student proprioQ → Teacher dual FootQ.

        Returns None (and warns once) when Teacher Q is not dual FootQ ``(B,2,D)``.
        """
        if teacher_q.ndim != 3 or int(teacher_q.shape[1]) != 2:
            if not self._query_align_warned:
                print(
                    "[INFO] query_loss_coef>0 but Teacher query is not dual FootQ "
                    f"(shape={tuple(teacher_q.shape)}); skipping query distill."
                )
                self._query_align_warned = True
            return None
        # Student Q: (B,1,E) or (B,E)
        if student_q.ndim == 3:
            embed_dim = int(student_q.shape[-1])
        elif student_q.ndim == 2:
            embed_dim = int(student_q.shape[-1])
        else:
            raise ValueError(
                f"Unexpected Student query shape {tuple(student_q.shape)}; "
                "expected (B,1,E) or (B,E)."
            )
        token_dim = int(teacher_q.shape[-1])
        out_dim = 2 * token_dim
        if self.query_align_proj is None:
            self._create_query_align_proj(embed_dim, out_dim)
            print(
                f"[INFO] StudentBC query_align_proj: Linear({embed_dim} → {out_dim}) "
                f"for proprioQ→FootQ (Teacher token_dim={token_dim})."
            )
        else:
            self._create_query_align_proj(embed_dim, out_dim)
        return self.query_align_proj

    @staticmethod
    def _flatten_student_query(student_q: torch.Tensor) -> torch.Tensor:
        """``(B,1,E)`` or ``(B,E)`` → ``(B,E)``."""
        if student_q.ndim == 3:
            if int(student_q.shape[1]) != 1:
                raise ValueError(
                    f"Student proprioQ expected (B,1,E), got {tuple(student_q.shape)}."
                )
            return student_q.squeeze(1)
        if student_q.ndim == 2:
            return student_q
        raise ValueError(f"Unexpected Student query shape {tuple(student_q.shape)}.")

    def act(
        self,
        student_obs,
        teacher_obs,
        *,
        student_extras=None,
        teacher_extras=None,
        collection_mode: str = "teacher",
        controller_is_teacher: torch.Tensor | None = None,
        dagger_beta: float = 0.0,
    ) -> torch.Tensor:
        """Pre-step μ_S / μ_T; optional per-env Teacher-act mixture; cache BC label.

        Collection order::

            obs_t / priv_t
              ├─ Student(obs_t) → μ_S → joints_S = Student(a_SONIC_S + λ·μ_S)
              └─ Teacher(priv_t) → μ_T → joints_T = Teacher(a_SONIC_T + λ·μ_T)
                    ↓
            env.step(joints_T on teacher-ctrl else joints_S)
                    ↓
            process_env_step stores (obs_t, μ_T [, tokens_T, ctx_T]) for all envs

        Critical: Δa must be mapped with the **same** module that produced the
        accompanying ``a_SONIC`` (do **not** plug μ_T into Student.a_SONIC).
        """
        del dagger_beta  # residual linear β removed; use per-env Teacher-act ratio

        with torch.no_grad():
            teacher_mu = self.teacher.act_inference(teacher_obs, extras=teacher_extras)
            joints_t = self.teacher.residual_to_joint_actions(teacher_mu)
            teacher_tokens = self._teacher_terrain_tokens(self.teacher)
            teacher_ctx = self._teacher_forward_field(
                self.teacher, self.ctx_target_field
            )
            if self.ctx_loss_coef > 0 and teacher_ctx is None:
                raise RuntimeError(
                    f"Teacher missing distillation target {self.ctx_target_field}"
                )
            if (
                self.ctx_loss_coef > 0
                and self.ctx_target_field == "pre_trunk"
                and teacher_ctx.shape[-1] != 1024
            ):
                raise ValueError("pre_trunk distillation requires four 256-D branches")
            teacher_query = self._teacher_query(self.teacher)

        mode = str(collection_mode).strip().lower()
        if mode in ("dagger", "mix", "mixture"):
            mode = "student"

        student_mu = None
        if mode == "teacher":
            residual = teacher_mu
            joints = joints_t
        elif mode == "student":
            with torch.no_grad():
                student_mu = self.student.act(student_obs, extras=student_extras)
                joints_s = self.student.residual_to_joint_actions(student_mu)
            if not self._logged_a_sonic_align:
                # One-shot sanity: how far apart are the two SONIC baselines?
                a_t = self.teacher.actor_module._last_forward_output.get("a_sonic")
                a_s = self.student.student_module._last_forward_output.get("a_sonic")
                if (
                    torch.is_tensor(a_t)
                    and torch.is_tensor(a_s)
                    and a_t.shape == a_s.shape
                ):
                    d = (a_t - a_s).abs().mean().item()
                    print(
                        f"[INFO] |a_SONIC_T - a_SONIC_S| mean={d:.6f} "
                        "(should be ≪1 if SONIC weights/inputs aligned)"
                    )
                self._logged_a_sonic_align = True
            if controller_is_teacher is None:
                residual = student_mu
                joints = joints_s
            else:
                mask = controller_is_teacher.view(-1).to(
                    device=student_mu.device, dtype=torch.bool
                )
                if mask.numel() != student_mu.shape[0]:
                    raise ValueError(
                        f"controller_is_teacher length {mask.numel()} != "
                        f"num_envs {student_mu.shape[0]}"
                    )
                m = mask.unsqueeze(-1)
                residual = torch.where(m, teacher_mu, student_mu)
                joints = torch.where(m, joints_t, joints_s)
        else:
            raise ValueError(
                f"Unknown collection_mode={collection_mode!r} (expected teacher|student)"
            )

        self._joint_actions = joints.detach()
        # Cache pre-step pair; process_env_step must not overwrite with s_{t+1}.
        self.transition = {
            "student_obs": student_obs.detach()
            if torch.is_tensor(student_obs)
            else student_obs,
            "teacher_mu": teacher_mu.detach(),
            "actions": residual.detach(),
            "joints": joints.detach(),
        }
        if teacher_tokens is not None:
            self.transition["teacher_tokens"] = teacher_tokens.detach()
        if teacher_ctx is not None:
            self.transition["teacher_ctx"] = teacher_ctx.detach()
        if teacher_query is not None:
            self.transition["teacher_query"] = teacher_query.detach()
        if student_mu is not None:
            self.transition["student_mu"] = student_mu.detach()
        if controller_is_teacher is not None and mode == "student":
            self.transition["controller_is_teacher"] = (
                controller_is_teacher.view(-1).detach().to(dtype=torch.bool)
            )
        return residual

    def get_joint_actions(self) -> torch.Tensor:
        """Joint targets from the last ``act()`` (controller-consistent residual→joint)."""
        if self._joint_actions is None:
            raise RuntimeError("Call act() before get_joint_actions().")
        return self._joint_actions

    def process_env_step(
        self,
        rewards,
        dones,
        infos,
        keep_mask=None,
        sample_meta: dict[str, torch.Tensor] | None = None,
    ):
        """Append transitions using the **pre-step** cache from ``act()``.

        Stock Distillation stores every transition. DAgger V1 keeps the pre-step
        that *caused* a hard terminate (Teacher μ on s_t is a valuable recovery
        label). Optional ``keep_mask`` may still drop sticky/path-bad frames when
        enabled by the bootstrap filter.
        """
        del rewards
        if self.storage is None:
            raise RuntimeError("Call init_storage before process_env_step.")
        if not self.transition:
            return

        dones_b = dones.view(-1).to(dtype=torch.bool)
        infos = infos or {}
        time_outs = infos.get("time_outs")
        if time_outs is None:
            hard = dones_b
            timeout = torch.zeros_like(dones_b)
        else:
            timeout = time_outs.view(-1).to(device=dones_b.device, dtype=torch.bool)
            hard = dones_b & ~timeout

        if keep_mask is None:
            # Official Distillation: keep all (including terminal-causing pre-steps).
            valid = torch.ones_like(dones_b)
        else:
            valid = keep_mask.view(-1).to(device=dones_b.device, dtype=torch.bool)
            if valid.numel() != dones_b.numel():
                raise ValueError(
                    f"keep_mask length {valid.numel()} != num_envs {dones_b.numel()}"
                )

        obs = self.transition.get("student_obs")
        mu = self.transition.get("teacher_mu")
        tokens = self.transition.get("teacher_tokens")
        ctx = self.transition.get("teacher_ctx")
        query = self.transition.get("teacher_query")
        student_mu = self.transition.get("student_mu")
        if not (torch.is_tensor(obs) and torch.is_tensor(mu)):
            self.transition = {}
            return
        obs = obs.detach().to(self.device)
        mu = mu.detach().to(self.device)
        if torch.is_tensor(tokens):
            tokens = tokens.detach().to(self.device)
        else:
            tokens = None
        if torch.is_tensor(ctx):
            ctx = ctx.detach().to(self.device)
        else:
            ctx = None
        if torch.is_tensor(query):
            query = query.detach().to(self.device)
        else:
            query = None
        if torch.is_tensor(student_mu):
            student_mu = student_mu.detach().to(self.device)
        else:
            student_mu = None

        n = int(dones_b.numel())
        self._collect_total += n
        self._collect_hard += int(hard.sum().item())
        self._collect_timeout += int(timeout.sum().item())

        ctrl_t = self.transition.get("controller_is_teacher")
        if torch.is_tensor(ctrl_t):
            self._teacher_ctrl_count += int(
                ctrl_t.view(-1).to(dtype=torch.bool).sum().item()
            )

        # Teacher quality on pre-step labels (esp. states that then hard-terminated).
        mu_abs = mu.abs().mean(dim=-1)
        if student_mu is not None:
            e_st = (student_mu - mu).abs().mean(dim=-1)
        else:
            e_st = torch.zeros(n, device=self.device, dtype=torch.float)

        if bool(hard.any()):
            self._hard_quality_count += int(hard.sum().item())
            self._hard_mu_abs += float(mu_abs[hard].sum().item())
            self._hard_e_st += float(e_st[hard].sum().item())

        meta = sample_meta or {}
        near = meta.get("moderate_dev")
        if near is not None:
            near_b = near.view(-1).to(device=self.device) > 0.5
            if bool(near_b.any()):
                self._near_fall_count += int(near_b.sum().item())
                self._near_fall_mu_abs += float(mu_abs[near_b].sum().item())
                self._near_fall_e_st += float(e_st[near_b].sum().item())

        if bool(valid.any()):
            self._collect_valid += int(valid.sum().item())
            self.storage["student_obs"].append(obs[valid])
            self.storage["teacher_mu"].append(mu[valid])
            if tokens is not None:
                self.storage["teacher_tokens"].append(tokens[valid])
            if ctx is not None:
                self.storage["teacher_ctx"].append(ctx[valid])
            if query is not None:
                self.storage["teacher_query"].append(query[valid])

        self.transition = {}

    def clear_storage(self):
        if self.storage is not None:
            for key in self.storage:
                self.storage[key].clear()

    def update(self) -> dict[str, float]:
        """Update from fresh rollout samples, then clear the buffer."""
        total = max(1, int(self._collect_total))
        stats = {
            "valid_rollout_frac": float(self._collect_valid) / float(total),
            "hard_terminate_frac": float(self._collect_hard) / float(total),
            "timeout_frac": float(self._collect_timeout) / float(total),
            "valid_transitions": float(self._collect_valid),
            "collected_transitions": float(self._collect_total),
            "teacher_act_frac": float(self._teacher_ctrl_count) / float(total),
            # Retain zero-valued counters for checkpoint compatibility.
            "hard_lookback_dropped": 0.0,
            "hard_lookback_drop_frac": 0.0,
        }
        if self._near_fall_count > 0:
            nf = float(self._near_fall_count)
            stats["teacher_near_fall_count"] = nf
            stats["teacher_near_fall_mu_abs"] = self._near_fall_mu_abs / nf
            stats["teacher_near_fall_e_st"] = self._near_fall_e_st / nf
        else:
            stats["teacher_near_fall_count"] = 0.0
            stats["teacher_near_fall_mu_abs"] = 0.0
            stats["teacher_near_fall_e_st"] = 0.0
        if self._hard_quality_count > 0:
            hc = float(self._hard_quality_count)
            stats["teacher_hard_term_count"] = hc
            stats["teacher_hard_term_mu_abs"] = self._hard_mu_abs / hc
            stats["teacher_hard_term_e_st"] = self._hard_e_st / hc
        else:
            stats["teacher_hard_term_count"] = 0.0
            stats["teacher_hard_term_mu_abs"] = 0.0
            stats["teacher_hard_term_e_st"] = 0.0

        empty_stats = {
            **stats,
            "bc_loss": 0.0,
            "mu_loss": 0.0,
            "token_loss": 0.0,
            "ctx_loss": 0.0,
            "query_loss": 0.0,
        }
        local_batch = (
            0
            if self.storage is None or not self.storage["teacher_mu"]
            else sum(int(t.shape[0]) for t in self.storage["teacher_mu"])
        )
        # Keep all ranks on the same update/reduce schedule under dist2.
        if self.is_multi_gpu:
            batch_t = torch.tensor([local_batch], device=self.device, dtype=torch.long)
            torch.distributed.all_reduce(batch_t, op=torch.distributed.ReduceOp.MIN)
            shared_batch = int(batch_t.item())
        else:
            shared_batch = local_batch
        if shared_batch <= 0:
            self.clear_storage()
            self._reset_collect_stats()
            return empty_stats

        teacher_mu = torch.cat(self.storage["teacher_mu"], dim=0)[:shared_batch]
        student_obs = torch.cat(self.storage["student_obs"], dim=0)[:shared_batch]
        has_tokens = bool(self.storage["teacher_tokens"]) and self.token_loss_coef > 0.0
        teacher_tokens = (
            torch.cat(self.storage["teacher_tokens"], dim=0)[:shared_batch]
            if has_tokens
            else None
        )
        has_ctx = bool(self.storage["teacher_ctx"]) and self.ctx_loss_coef > 0.0
        teacher_ctx = (
            torch.cat(self.storage["teacher_ctx"], dim=0)[:shared_batch]
            if has_ctx
            else None
        )
        has_query = bool(self.storage["teacher_query"]) and self.query_loss_coef > 0.0
        teacher_query = (
            torch.cat(self.storage["teacher_query"], dim=0)[:shared_batch]
            if has_query
            else None
        )
        batch = shared_batch
        num_mini = max(1, int(self.num_mini_batches))
        mini = max(1, batch // num_mini)

        self.student.train()
        mean_loss = 0.0
        mean_mu = 0.0
        mean_tok = 0.0
        mean_ctx = 0.0
        mean_query = 0.0
        updates = 0
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(batch, device=teacher_mu.device)
            # Fixed mini-batch count so every rank issues the same # of reduces.
            for mb in range(num_mini):
                start = (mb * mini) % batch
                idx = indices[start : start + mini]
                if idx.numel() < mini:
                    # Wrap for the last incomplete slice so step count stays fixed.
                    need = mini - int(idx.numel())
                    idx = torch.cat([idx, indices[:need]], dim=0)
                pred = self.student.act(student_obs[idx])
                mu_loss = self.loss_fn(pred, teacher_mu[idx], **self._loss_kwargs)
                tok_loss = pred.new_zeros(())
                ctx_loss = pred.new_zeros(())
                query_loss = pred.new_zeros(())
                if teacher_tokens is not None:
                    stok = self._student_terrain_tokens(self.student)
                    if stok is None:
                        raise RuntimeError(
                            "token_loss_coef>0 but Student forward did not expose "
                            "terrain_tokens / depth_tokens."
                        )
                    ttok = teacher_tokens[idx]
                    if stok.shape != ttok.shape:
                        raise ValueError(
                            f"Student tokens {tuple(stok.shape)} != "
                            f"Teacher tokens {tuple(ttok.shape)}"
                        )
                    tok_loss = self.token_loss_fn(stok, ttok, **self._token_loss_kwargs)
                if teacher_ctx is not None:
                    sctx = self._student_forward_field(
                        self.student, self.ctx_target_field
                    )
                    if sctx is None:
                        raise RuntimeError(
                            "ctx_loss_coef>0 but Student forward did not expose ctx "
                            "(post-attn trunk context)."
                        )
                    tctx = teacher_ctx[idx]
                    if sctx.shape != tctx.shape:
                        raise ValueError(
                            f"Student ctx {tuple(sctx.shape)} != "
                            f"Teacher ctx {tuple(tctx.shape)}"
                        )
                    ctx_loss = self.ctx_loss_fn(sctx, tctx, **self._ctx_loss_kwargs)
                if teacher_query is not None:
                    sq = self._student_query(self.student)
                    if sq is None:
                        raise RuntimeError(
                            "query_loss_coef>0 but Student forward did not expose query "
                            "(proprioQ)."
                        )
                    tq = teacher_query[idx]
                    proj = self._ensure_query_align_proj(sq, tq)
                    if proj is not None:
                        e_p = self._flatten_student_query(sq)
                        q_hat = proj(e_p).view(e_p.shape[0], 2, tq.shape[-1])
                        query_loss = self.query_loss_fn(
                            q_hat, tq, **self._query_loss_kwargs
                        )
                loss = (
                    mu_loss
                    + self.token_loss_coef * tok_loss
                    + self.ctx_loss_coef * ctx_loss
                    + self.query_loss_coef * query_loss
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                clip_params = list(self.student.trainable_parameters())
                if self.query_align_proj is not None:
                    clip_params = clip_params + list(self.query_align_proj.parameters())
                nn.utils.clip_grad_norm_(clip_params, self.max_grad_norm)
                self.optimizer.step()
                mean_loss += float(loss.item())
                mean_mu += float(mu_loss.item())
                mean_tok += float(tok_loss.item()) if torch.is_tensor(tok_loss) else 0.0
                mean_ctx += float(ctx_loss.item()) if torch.is_tensor(ctx_loss) else 0.0
                mean_query += (
                    float(query_loss.item()) if torch.is_tensor(query_loss) else 0.0
                )
                updates += 1

        self.clear_storage()
        self._reset_collect_stats()
        self.num_updates += 1
        denom = max(1, updates)
        stats["bc_loss"] = mean_loss / denom
        stats["mu_loss"] = mean_mu / denom
        stats["token_loss"] = mean_tok / denom
        stats["ctx_loss"] = mean_ctx / denom
        if self.ctx_target_field == "pre_trunk":
            stats["pre_trunk_loss"] = stats["ctx_loss"]
        stats["query_loss"] = mean_query / denom
        return stats

    def _grad_parameters(self) -> list[nn.Parameter]:
        params = list(self.student.trainable_parameters())
        if self.query_align_proj is not None:
            params = params + list(self.query_align_proj.parameters())
        return params

    def broadcast_parameters(self) -> None:
        """Broadcast Student (+ optional query-align) weights from rank 0."""
        payload = [self.student.state_dict()]
        if self.query_align_proj is not None:
            payload.append(self.query_align_proj.state_dict())
        else:
            payload.append(None)
        torch.distributed.broadcast_object_list(payload, src=0)
        self.student.load_state_dict(payload[0])
        if payload[1] is not None:
            if self.query_align_proj is None:
                # Rank>0 may not have built the head yet; recreate from state shapes.
                weight = payload[1]["weight"]
                self._create_query_align_proj(
                    int(weight.shape[1]), int(weight.shape[0])
                )
            self.query_align_proj.load_state_dict(payload[1], strict=True)

    def reduce_parameters(self) -> None:
        """Average gradients across ranks (called after each backward)."""
        grads = [
            param.grad.view(-1)
            for param in self._grad_parameters()
            if param.grad is not None
        ]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= float(self.gpu_world_size)
        offset = 0
        for param in self._grad_parameters():
            if param.grad is None:
                continue
            numel = param.numel()
            param.grad.data.copy_(
                all_grads[offset : offset + numel].view_as(param.grad.data)
            )
            offset += numel
