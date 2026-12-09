from __future__ import annotations

from typing import Any
import torch


def decode_dense_features(
    study: Any, prepared: tuple[Any, ...], features: torch.Tensor, task: str
):
    encoding = prepared[-1]
    if features.ndim != 4 or features.shape != encoding.local_features[0].shape:
        raise ValueError(f"{task} fused feature shape changed")
    model = study.model
    batch = model.agents_to_batch(features[None])
    if task == "detection":
        decoded = model.get_decoded_layers(
            list(encoding.encoded_layers), batch, encoding.batch_size
        )
        return model.get_cls_loc_result(decoded[0])[2]
    if task == "segmentation":
        x5 = model.down4(batch)
        x6 = model.up1(x5, batch)
        x7 = model.up2(x6, encoding.x3)
        x8 = model.up3(x7, encoding.x2)
        x9 = model.up4(x8, encoding.x1)
        return model.outc(x9)
    raise ValueError(f"dense decoder is unavailable for task {task}")
