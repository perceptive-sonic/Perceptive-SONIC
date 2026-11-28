"""Headless base class for the AMASS G1 retargeter."""

from omegaconf import DictConfig


class BaseRetargeter:
    def __init__(self, config: DictConfig):
        self.config = config
        self.enable_viewer = bool(config.viewer.enable_viewer)
        if self.enable_viewer:
            raise ValueError("The packaged AMASS retargeter runs without a viewer")
        self.paused = False

    def update(self, extras):
        self.motion_fps = extras["fps"]

    def finish(self):
        pass
