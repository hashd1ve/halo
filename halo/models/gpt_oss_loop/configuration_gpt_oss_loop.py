"""Configuration of gpt-oss with a looped span of decoder layers. The loop fields keep Inkling-2-Mini's names
(``loop_layer_index_start`` / ``_end``, ``loop_num_passes``, ``loop_gate_rank``), which Halo's loop introspection
reads."""

from huggingface_hub.dataclasses import strict
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig


@strict
class GptOssLoopConfig(GptOssConfig):
    r"""
    loop_layer_index_start (`int`, *optional*, defaults to 8):
        Index of the first looped decoder layer.
    loop_layer_index_end (`int`, *optional*, defaults to 16):
        Index after the last looped decoder layer.
    loop_num_passes (`int`, *optional*, defaults to 3):
        Passes over the looped layers per forward at inference, and the most any training forward runs.
    loop_gate_rank (`int`, *optional*, defaults to 64):
        Rank of the message gates' projections.
    loop_train_pass_weights (`list[float]`, *optional*):
        Relative weight of each pass count `1..len(loop_train_pass_weights)` drawn per training forward; `None` runs
        `loop_num_passes` in training too.
    loop_pass_adapter_rank (`int`, *optional*, defaults to 0):
        Rank of each later pass's own low-rank deltas on a looped layer's attention projections; 0 builds none.
    loop_pass_router_rank (`int`, *optional*, defaults to 0):
        Rank of each later pass's own low-rank shift of a looped layer's router input; 0 builds none.
    """

    model_type = "gpt_oss_loop"

    loop_layer_index_start: int = 8
    loop_layer_index_end: int = 16
    loop_num_passes: int = 3
    loop_gate_rank: int = 64
    loop_train_pass_weights: list[float] | None = None
    loop_pass_adapter_rank: int = 0
    loop_pass_router_rank: int = 0

    def validate_architecture(self):
        if not 0 <= self.loop_layer_index_start < self.loop_layer_index_end <= self.num_hidden_layers:
            raise ValueError(
                f"the looped span [{self.loop_layer_index_start}, {self.loop_layer_index_end}) must be a non-empty "
                f"range of the {self.num_hidden_layers} decoder layers"
            )
        if self.loop_num_passes < 1:
            raise ValueError(f"`loop_num_passes` ({self.loop_num_passes}) must be at least 1")
        if self.loop_gate_rank < 1:
            raise ValueError(f"`loop_gate_rank` ({self.loop_gate_rank}) must be at least 1")
        for field in ("loop_pass_adapter_rank", "loop_pass_router_rank"):
            if getattr(self, field) < 0:
                raise ValueError(f"`{field}` ({getattr(self, field)}) must be 0 (none) or a positive rank")
        weights = self.loop_train_pass_weights
        if weights is not None:
            if not 1 <= len(weights) <= self.loop_num_passes:
                raise ValueError(
                    f"`loop_train_pass_weights` gives {len(weights)} pass counts; it needs 1 to "
                    f"`loop_num_passes` ({self.loop_num_passes})"
                )
            if any(weight < 0 for weight in weights) or sum(weights) <= 0:
                raise ValueError(f"`loop_train_pass_weights` ({weights}) must be non-negative with a positive sum")

    @property
    def total_num_hidden_layers(self) -> int:
        """Decoder-layer calls per forward at `loop_num_passes`."""
        loop_layers = self.loop_layer_index_end - self.loop_layer_index_start
        return self.num_hidden_layers + (self.loop_num_passes - 1) * loop_layers


__all__ = ["GptOssLoopConfig"]
