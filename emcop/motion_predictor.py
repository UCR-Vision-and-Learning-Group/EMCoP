from __future__ import annotations

from emcop.motion_config import FUTURE_FRAMES
from emcop.motion_config import HISTORY_FRAMES
from emcop.motion_coordinates import HISTORY_INPUT_DIM
from emcop.motion_coordinates import SOURCE_META_DIM
from torch import nn
import torch


def mlp(
    input_dim: int, hidden_dim: int, output_dim: int, layers: int = 3
) -> nn.Sequential:
    values: list[nn.Module] = []
    current = input_dim
    for _ in range(layers - 1):
        values.extend(
            (nn.Linear(current, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        )
        current = hidden_dim
    values.append(nn.Linear(current, output_dim))
    return nn.Sequential(*values)


class CMPMotionPredictor(nn.Module):

    def __init__(
        self,
        *,
        hidden_dim: int = 192,
        history_layers: int = 4,
        aggregation_layers: int = 3,
        attention_heads: int = 8,
        motion_modes: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.motion_modes = int(motion_modes)
        self.history_embedding = mlp(HISTORY_INPUT_DIM, hidden_dim, hidden_dim, 2)
        self.history_position = nn.Parameter(torch.zeros(HISTORY_FRAMES, hidden_dim))
        self.history_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        history_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(history_layer, history_layers)
        self.source_metadata = mlp(SOURCE_META_DIM, hidden_dim, hidden_dim, 2)
        self.mode_embedding = nn.Parameter(torch.empty(motion_modes, hidden_dim))
        self.base_decoder = mlp(hidden_dim, hidden_dim * 2, FUTURE_FRAMES * 2, 3)
        self.base_score = mlp(hidden_dim, hidden_dim, 1, 2)
        self.prediction_embedding = mlp(FUTURE_FRAMES * 2, hidden_dim, hidden_dim, 2)
        self.aggregation_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        aggregation_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.aggregation_encoder = nn.TransformerEncoder(
            aggregation_layer, aggregation_layers
        )
        self.aggregation_decoder = mlp(hidden_dim, hidden_dim * 2, FUTURE_FRAMES * 2, 3)
        self.aggregation_score = mlp(hidden_dim, hidden_dim, 1, 2)
        self.availability = mlp(hidden_dim, hidden_dim, 1, 2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.mode_embedding, std=0.02)
        nn.init.normal_(self.history_position, std=0.02)
        nn.init.normal_(self.history_cls, std=0.02)
        nn.init.normal_(self.aggregation_cls, std=0.02)
        last = self.aggregation_decoder[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def encode_histories(
        self, history: torch.Tensor, source_mask: torch.Tensor
    ) -> torch.Tensor:
        batch, sources, steps, _ = history.shape
        flattened = history.reshape(batch * sources, steps, -1)
        valid_steps = flattened[..., 8] > 0
        tokens = self.history_embedding(flattened) + self.history_position[None]
        cls = self.history_cls.expand(batch * sources, -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        padding = torch.cat(
            (
                torch.zeros(
                    batch * sources, 1, dtype=torch.bool, device=history.device
                ),
                ~valid_steps,
            ),
            dim=1,
        )
        encoded = self.history_encoder(tokens, src_key_padding_mask=padding)[:, 0]
        encoded = encoded.reshape(batch, sources, self.hidden_dim)
        return encoded * source_mask[..., None].to(encoded.dtype)

    def source_predictions(
        self, source_features: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, sources, _ = source_features.shape
        mode_features = source_features[:, :, None] + self.mode_embedding[None, None]
        residual = self.base_decoder(mode_features).reshape(
            batch, sources, self.motion_modes, FUTURE_FRAMES, 2
        )
        last_velocity = history[:, :, -1, 2:4]
        times = (
            torch.arange(
                1, FUTURE_FRAMES + 1, device=history.device, dtype=history.dtype
            )
            * 0.2
        )
        constant_velocity = (
            last_velocity[:, :, None, None] * times[None, None, None, :, None]
        )
        trajectories = constant_velocity + residual
        scores = self.base_score(mode_features).squeeze(-1)
        return (trajectories, scores)

    def forward(
        self,
        history: torch.Tensor,
        source_meta: torch.Tensor,
        source_mask: torch.Tensor,
        *,
        aggregate: bool,
    ) -> dict[str, torch.Tensor]:
        source_mask = source_mask.bool()
        availability = source_mask.any(dim=1)
        safe_mask = source_mask.clone()
        safe_mask[~availability, 0] = True
        source_features = self.encode_histories(history, safe_mask)
        source_features = source_features + self.source_metadata(source_meta)
        source_features = source_features * safe_mask[..., None].to(
            source_features.dtype
        )
        source_trajectories, source_scores = self.source_predictions(
            source_features, history
        )
        if not aggregate:
            first = safe_mask.to(history.dtype).argmax(dim=1)
            row = torch.arange(len(history), device=history.device)
            return {
                "trajectories": source_trajectories[row, first],
                "scores": source_scores[row, first],
                "availability_logits": self.availability(
                    source_features[row, first]
                ).squeeze(-1),
                "available": availability,
                "source_trajectories": source_trajectories,
                "source_mask": source_mask,
            }
        source_mode_weights = torch.softmax(source_scores, dim=-1)
        source_mean_trajectory = (
            source_trajectories * source_mode_weights[..., None, None]
        ).sum(dim=2)
        trajectory_tokens = self.prediction_embedding(
            source_mean_trajectory.flatten(start_dim=2)
        )
        tokens = source_features + trajectory_tokens
        cls = self.aggregation_cls.expand(len(history), -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        padding = torch.cat(
            (
                torch.zeros(len(history), 1, dtype=torch.bool, device=history.device),
                ~safe_mask,
            ),
            dim=1,
        )
        context = self.aggregation_encoder(tokens, src_key_padding_mask=padding)[:, 0]
        weights = torch.softmax(source_scores, dim=-1).amax(dim=-1)
        weights = weights.masked_fill(~safe_mask, -10000.0).softmax(dim=1)
        base = (source_trajectories * weights[:, :, None, None, None]).sum(dim=1)
        mode_features = context[:, None] + self.mode_embedding[None]
        refinement = self.aggregation_decoder(mode_features).reshape(
            len(history), self.motion_modes, FUTURE_FRAMES, 2
        )
        return {
            "trajectories": base + refinement,
            "scores": self.aggregation_score(mode_features).squeeze(-1),
            "availability_logits": self.availability(context).squeeze(-1),
            "available": availability,
            "source_trajectories": source_trajectories,
            "source_mask": source_mask,
        }
