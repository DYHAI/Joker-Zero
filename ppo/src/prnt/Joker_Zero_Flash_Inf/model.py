"""White-stake endless training variant of the three-layer Joker-Zero-Flash model."""

from __future__ import annotations

from typing import Any

from prnt.Joker_Zero_Flash.model import JokerZeroFlashNet

INF_ARCHITECTURE = "joker_zero_flash_three_layer_white_endless"
INF_RELEASE_VERSION = 1


class JokerZeroFlashInfNet(JokerZeroFlashNet):
    """The unchanged Flash network, identified as the White-endless training variant."""

    @property
    def experiment_config(self) -> dict[str, Any]:
        metadata = super().experiment_config
        metadata["architecture"] = INF_ARCHITECTURE
        metadata["inf_config"] = {
            "release_version": INF_RELEASE_VERSION,
            "stake": "white",
            "endless_after_ante8": True,
            "reward": "ante_depth_sqrt",
        }
        return metadata


__all__ = [
    "INF_ARCHITECTURE",
    "INF_RELEASE_VERSION",
    "JokerZeroFlashInfNet",
]
