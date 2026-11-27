from dataclasses import dataclass


@dataclass(frozen=True)
class PathGuidingConfig:
    train_frames: int
    render_frames: int
    spp_per_frame: int = 1
    max_depth: int = 10
    rr_depth: int = 5
    guide_fraction: float = 0.5
    guide_warmup_frames: int = 4
    optimizer_steps_per_frame: int = 1
    training_batch_size: int = 262144
    replay_capacity: int = 1048576
    learning_rate: float = 0.005
    max_importance_weight: float | None = None

    def __post_init__(self):
        positive = {
            "train_frames": self.train_frames,
            "render_frames": self.render_frames,
            "spp_per_frame": self.spp_per_frame,
            "max_depth": self.max_depth,
            "optimizer_steps_per_frame": self.optimizer_steps_per_frame,
            "training_batch_size": self.training_batch_size,
            "replay_capacity": self.replay_capacity,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if self.rr_depth < 0:
            raise ValueError("rr_depth must be non-negative")
        if not 0.0 <= self.guide_fraction < 1.0:
            raise ValueError(
                "guide_fraction must be in [0, 1) so BSDF sampling "
                "always retains support"
            )
        if self.guide_warmup_frames < 0:
            raise ValueError(
                "guide_warmup_frames must be non-negative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if (
            self.max_importance_weight is not None
            and self.max_importance_weight <= 0
        ):
            raise ValueError(
                "max_importance_weight must be positive when set")

    @property
    def total_frames(self):
        return self.train_frames + self.render_frames

    def is_training_frame(self, frame_index):
        return frame_index < self.train_frames

    def guiding_fraction(self, frame_index):
        if not self.is_training_frame(frame_index):
            return self.guide_fraction
        if self.guide_warmup_frames == 0:
            return self.guide_fraction
        progress = min(
            1.0, frame_index / self.guide_warmup_frames)
        return self.guide_fraction * progress
