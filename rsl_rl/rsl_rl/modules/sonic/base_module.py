"""Config-driven network blocks used by SONIC policies."""

from __future__ import annotations

import torch.nn as nn

from rsl_rl.modules.sonic.utils import to_config


def _get_norm(norm_type, dim):
    if norm_type is None:
        return None
    if norm_type == "layer_norm":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported norm type: {norm_type}")


class ResidualBlock(nn.Module):
    """Residual linear block used by SONIC residual MLPs."""

    def __init__(self, dim, norm_type="layer_norm", activation="SiLU"):
        super().__init__()
        layers = [nn.Linear(dim, dim)]
        norm = _get_norm(norm_type, dim)
        if norm is not None:
            layers.append(norm)
        layers.append(getattr(nn, activation)())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.block(x)


class ResidualMLP(nn.Module):
    """MLP with residual blocks between input and output projections."""

    def __init__(self, input_dim, hidden_dim, output_dim, depth, norm="layer_norm", activation="SiLU"):
        super().__init__()
        input_layers = [nn.Linear(input_dim, hidden_dim)]
        norm_layer = _get_norm(norm, hidden_dim)
        if norm_layer is not None:
            input_layers.append(norm_layer)
        input_layers.append(getattr(nn, activation)())
        self.input_layer = nn.Sequential(*input_layers)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, norm_type=norm, activation=activation) for _ in range(depth)]
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.output_layer(self.res_blocks(self.input_layer(x)))


class BaseModule(nn.Module):
    """SONIC-compatible config-driven module.

    This keeps the same ``module.*`` parameter names as the GR00T implementation
    for MLP/GRU/ResidualMLP blocks, which is what the released SONIC policy uses.
    """

    def __init__(
        self,
        obs_dim_dict=None,
        module_config_dict=None,
        module_dim_dict=None,
        env_config=None,
        algo_config=None,
        process_output_dim=False,
        input_dim=None,
        output_dim=None,
        num_input_temporal_dims=None,
        num_output_temporal_dims=None,
        **kwargs,
    ):
        super().__init__()
        self.env_config = env_config
        self.algo_config = algo_config
        self.obs_dim_dict = obs_dim_dict or getattr(getattr(env_config, "robot", None), "algo_obs_dim_dict", {})
        self.module_dim_dict = module_dim_dict or {}
        self.module_config_dict = to_config(module_config_dict or {})

        if process_output_dim:
            output_spec = self.module_config_dict["output_dim"]
            if not isinstance(output_spec, list):
                output_spec = [output_spec]
            self.module_config_dict["output_dim"] = [
                getattr(env_config.robot, "actions_dim") if item == "robot_action_dim" else item for item in output_spec
            ]

        self.input_dim = input_dim if input_dim is not None else self._sum_dims(self.module_config_dict["input_dim"])
        self.output_dim = output_dim if output_dim is not None else self._sum_dims(self.module_config_dict["output_dim"])
        self.num_input_temporal_dims = num_input_temporal_dims
        self.num_output_temporal_dims = num_output_temporal_dims
        if self.num_input_temporal_dims is not None:
            self.input_dim *= self.num_input_temporal_dims
        if self.num_output_temporal_dims is not None:
            self.output_dim *= self.num_output_temporal_dims

        self._build_network_layer(self.module_config_dict.layer_config)

    def _sum_dims(self, spec):
        if isinstance(spec, int | float):
            return int(spec)
        if isinstance(spec, str):
            spec = [spec]
        total = 0
        for item in spec:
            if isinstance(item, int | float):
                total += int(item)
            elif item in self.obs_dim_dict:
                total += int(self.obs_dim_dict[item])
            elif item in self.module_dim_dict:
                total += int(self.module_dim_dict[item])
            else:
                raise ValueError(f"Unknown SONIC module dimension key: {item}")
        return total

    def _build_network_layer(self, layer_config):
        layer_type = layer_config["type"]
        if layer_type == "MLP":
            self._build_mlp_layer(layer_config)
        elif layer_type == "GRU":
            self.module = nn.GRU(
                input_size=self.input_dim,
                hidden_size=layer_config["hidden_dim"],
                num_layers=layer_config["num_layers"],
                batch_first=True,
            )
        elif layer_type == "ResidualMLP":
            self.module = ResidualMLP(
                input_dim=self.input_dim,
                hidden_dim=layer_config["hidden_dim"],
                output_dim=self.output_dim,
                depth=layer_config["depth"],
                norm=layer_config.get("norm", "layer_norm"),
                activation=layer_config.get("activation", "SiLU"),
            )
        else:
            raise NotImplementedError(f"Unsupported SONIC layer type: {layer_type}")

    def _build_mlp_layer(self, layer_config):
        hidden_dims = layer_config["hidden_dims"]
        activation_name = layer_config["activation"]
        layers = [nn.Linear(self.input_dim, hidden_dims[0]), getattr(nn, activation_name)()]
        for index, hidden_dim in enumerate(hidden_dims):
            if index == len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dim, self.output_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dims[index + 1]))
                layers.append(getattr(nn, activation_name)())
        self.module = nn.Sequential(*layers)

    def forward(self, input, hidden_state=None, **kwargs):
        if isinstance(input, dict):
            input_key = self.module_config_dict["input_dim"][0]
            input = input[input_key]
        if self.num_input_temporal_dims is not None:
            input = input.reshape(*input.shape[:-2], self.input_dim)
        if isinstance(self.module, nn.GRU):
            output, hidden_state = self.module(input, hidden_state)
        else:
            output = self.module(input)
        if self.num_output_temporal_dims is not None:
            output = output.reshape(
                *output.shape[:-1],
                self.num_output_temporal_dims,
                self.output_dim // self.num_output_temporal_dims,
            )
        return output
