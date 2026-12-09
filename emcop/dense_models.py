from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch


@dataclass
class DetectionEncoding:
    encoded_layers: list[torch.Tensor]
    local_features: torch.Tensor
    warp_size: tuple[int, ...]
    batch_size: int


@dataclass
class SegmentationEncoding:
    x1: torch.Tensor
    x2: torch.Tensor
    x3: torch.Tensor
    local_features: torch.Tensor
    batch_size: int


def build_masked_detection_class():
    from coperception.models.det.DiscoNet import DiscoNet

    class MaskedDetectionDiscoNet(DiscoNet):

        def encode_for_communication(
            self, bevs: torch.Tensor, batch_size: int = 1
        ) -> DetectionEncoding:
            encoded = self.u_encoder(bevs.permute(0, 1, 4, 2, 3))
            feature_maps, size = self.get_feature_maps_and_size(encoded)
            feature_list = self.build_feature_list(batch_size, feature_maps)
            local = self.build_local_communication_matrix(feature_list)
            return DetectionEncoding(encoded, local, size, batch_size)

        def predict_from_encoding(
            self,
            encoding: DetectionEncoding,
            trans_matrices: torch.Tensor,
            num_agent_tensor: torch.Tensor,
            *,
            broadcast_features: torch.Tensor | None = None,
            broadcast_enabled: torch.Tensor | None = None,
        ) -> tuple[dict[str, torch.Tensor], list[Any]]:
            local = encoding.local_features
            broadcast = local if broadcast_features is None else broadcast_features
            if broadcast.shape != local.shape:
                raise ValueError("broadcast feature shape changed")
            if broadcast_enabled is None:
                enabled = torch.ones(
                    local.shape[:2], dtype=torch.bool, device=local.device
                )
            else:
                enabled = broadcast_enabled.to(device=local.device, dtype=torch.bool)
            if tuple(enabled.shape) != tuple(local.shape[:2]):
                raise ValueError("broadcast_enabled must have shape [batch, agent]")
            updated = local.clone()
            saved_weights: list[Any] = []
            for batch in range(encoding.batch_size):
                active = int(num_agent_tensor[batch, 0].item())
                if active < 1 or active > self.agent_num:
                    raise ValueError("invalid active-agent count")
                for receiver in range(active):
                    target = local[batch, receiver]
                    neighbors = [target]
                    senders = [receiver]
                    for sender in range(active):
                        if sender == receiver or not bool(enabled[batch, sender]):
                            continue
                        masked_source = broadcast[batch, sender].unsqueeze(0)
                        matrix = broadcast.new_zeros((1, active, *broadcast.shape[-3:]))
                        matrix[0, sender] = masked_source[0]
                        warped = self.feature_transformation(
                            0,
                            sender,
                            receiver,
                            matrix,
                            trans_matrices[batch, receiver],
                            local.device,
                            encoding.warp_size,
                            trans_matrices[batch : batch + 1],
                        )
                        neighbors.append(warped)
                        senders.append(sender)
                    unnormalized = []
                    denominator = 0
                    for neighbor in neighbors:
                        weight = torch.exp(
                            torch.squeeze(
                                self.pixel_weighted_fusion(
                                    torch.cat((target, neighbor), dim=0).unsqueeze(0)
                                )
                            )
                        )
                        unnormalized.append(weight)
                        denominator = denominator + weight
                    weights = [weight / denominator for weight in unnormalized]
                    fused = sum(
                        (
                            weight * neighbor
                            for (weight, neighbor) in zip(weights, neighbors)
                        )
                    )
                    updated[batch, receiver] = fused
                    saved_weights.append(
                        {"receiver": receiver, "senders": senders, "weights": weights}
                    )
            fused_batch = self.agents_to_batch(updated)
            encoded_layers = list(encoding.encoded_layers)
            decoded = self.get_decoded_layers(
                encoded_layers, fused_batch, encoding.batch_size
            )
            _, _, result = self.get_cls_loc_result(decoded[0])
            return (result, saved_weights)

        def forward(
            self,
            bevs: torch.Tensor,
            trans_matrices: torch.Tensor,
            num_agent_tensor: torch.Tensor,
            batch_size: int = 1,
            *,
            broadcast_features: torch.Tensor | None = None,
            broadcast_enabled: torch.Tensor | None = None,
        ):
            encoding = self.encode_for_communication(bevs, batch_size)
            result, weights = self.predict_from_encoding(
                encoding,
                trans_matrices,
                num_agent_tensor,
                broadcast_features=broadcast_features,
                broadcast_enabled=broadcast_enabled,
            )
            if self.kd_flag:
                raise RuntimeError("fine-grained study requires kd_flag=False")
            return (result, weights)

    return MaskedDetectionDiscoNet


def build_masked_segmentation_class():
    from coperception.models.seg.DiscoNet import DiscoNet

    class MaskedSegmentationDiscoNet(DiscoNet):

        def encode_for_communication(self, bev: torch.Tensor) -> SegmentationEncoding:
            x1 = self.inc(bev)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            if self.compress_level > 0:
                raise RuntimeError("fine-grained study requires compress_level=0")
            batch_size = bev.size(0) // self.num_agent
            feature_list = self.build_feat_list(x4, batch_size)
            local = torch.cat(tuple(feature_list), 1)
            return SegmentationEncoding(x1, x2, x3, local, batch_size)

        def predict_from_encoding(
            self,
            encoding: SegmentationEncoding,
            trans_matrices: torch.Tensor,
            num_agent_tensor: torch.Tensor,
            *,
            broadcast_features: torch.Tensor | None = None,
            broadcast_enabled: torch.Tensor | None = None,
        ) -> torch.Tensor:
            local = encoding.local_features
            broadcast = local if broadcast_features is None else broadcast_features
            if broadcast.shape != local.shape:
                raise ValueError("broadcast feature shape changed")
            if broadcast_enabled is None:
                enabled = torch.ones(
                    local.shape[:2], dtype=torch.bool, device=local.device
                )
            else:
                enabled = broadcast_enabled.to(device=local.device, dtype=torch.bool)
            if tuple(enabled.shape) != tuple(local.shape[:2]):
                raise ValueError("broadcast_enabled must have shape [batch, agent]")
            updated = local.clone()
            warp_size = (1, *local.shape[-3:])
            for batch in range(encoding.batch_size):
                active = int(num_agent_tensor[batch, 0].item())
                if active < 1 or active > self.num_agent:
                    raise ValueError("invalid active-agent count")
                for receiver in range(active):
                    self.tg_agent = local[batch, receiver]
                    self.neighbor_feat_list = [self.tg_agent]
                    for sender in range(active):
                        if sender == receiver or not bool(enabled[batch, sender]):
                            continue
                        matrix = broadcast.new_zeros((1, active, *broadcast.shape[-3:]))
                        matrix[0, sender] = broadcast[batch, sender]
                        self.neighbor_feat_list.append(
                            self.feature_transformation(
                                0,
                                sender,
                                receiver,
                                matrix,
                                warp_size,
                                trans_matrices[batch : batch + 1],
                            )
                        )
                    updated[batch, receiver] = self.fusion()
            fused = self.agents_to_batch(updated)
            x5 = self.down4(fused)
            x6 = self.up1(x5, fused)
            x7 = self.up2(x6, encoding.x3)
            x8 = self.up3(x7, encoding.x2)
            x9 = self.up4(x8, encoding.x1)
            return self.outc(x9)

        def forward(
            self,
            bev: torch.Tensor,
            trans_matrices: torch.Tensor,
            num_agent_tensor: torch.Tensor,
            *,
            broadcast_features: torch.Tensor | None = None,
            broadcast_enabled: torch.Tensor | None = None,
        ) -> torch.Tensor:
            encoding = self.encode_for_communication(bev)
            return self.predict_from_encoding(
                encoding,
                trans_matrices,
                num_agent_tensor,
                broadcast_features=broadcast_features,
                broadcast_enabled=broadcast_enabled,
            )

    return MaskedSegmentationDiscoNet
