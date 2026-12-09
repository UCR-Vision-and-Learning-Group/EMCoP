from __future__ import annotations

from emcop.dense_models import build_masked_detection_class
from emcop.dense_models import build_masked_segmentation_class
from emcop.layouts import FeatureLayout
from typing import Any
from typing import Mapping
import argparse
import torch

TASK_SHAPES = {"detection": (256, 32, 32), "segmentation": (512, 32, 32)}


def checkpoint_state(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint does not contain a model state dictionary")
    result = {}
    for key, value in state.items():
        name = key.removeprefix("module.")
        if name in result:
            raise ValueError(f"duplicate normalized checkpoint key: {name}")
        result[name] = value
    return result


def scene_indices(dataset) -> dict[int, list[int]]:
    scenes = dataset.seq_scenes[0]
    if len(scenes) != len(dataset):
        raise RuntimeError("dataset scene index does not match frame count")
    result: dict[int, list[int]] = {}
    for index, scene in enumerate(scenes):
        result.setdefault(int(scene), []).append(index)
    for scene, indices in result.items():
        if len(indices) != 100:
            raise RuntimeError(f"scene {scene} has {len(indices)} frames, expected 100")
    return result


class SegmentationStudy:

    def __init__(self, args: argparse.Namespace, layout: FeatureLayout):
        from coperception.configs import Config
        from coperception.datasets import V2XSimSeg

        roots = [
            str(args.dataset_root / args.split / f"agent{agent}")
            for agent in range(1, 6)
        ]
        config = Config("train")
        config.com = "disco"
        config.inference = "activated"
        config.split = "test"
        self.dataset = V2XSimSeg(
            dataset_roots=roots,
            config=config,
            split="val",
            val=True,
            com="disco",
            bound="lowerbound",
            rsu=False,
        )
        model_class = build_masked_segmentation_class()
        self.model = model_class(
            config.in_channels,
            config.num_class,
            num_agent=5,
            kd_flag=False,
            compress_level=0,
            only_v2i=False,
        ).to(args.device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint_state(checkpoint), strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.config = config
        self.layout = layout
        self.device = torch.device(args.device)

    def prepare(self, index: int):
        entries = self.dataset[index]
        bev = torch.stack([torch.as_tensor(entry[0]) for entry in entries]).to(
            self.device, dtype=torch.float32
        )
        trans = (
            torch.stack([torch.as_tensor(entry[3]) for entry in entries], dim=0)
            .unsqueeze(0)
            .to(self.device)
        )
        sensors = (
            torch.stack([torch.as_tensor(entry[5]) for entry in entries])
            .reshape(1, -1)
            .to(self.device)
        )
        sensors = sensors - 1
        active = int(sensors[0, 0].item())
        encoding = self.model.encode_for_communication(
            bev.permute(0, 3, 1, 2).contiguous()
        )
        return (None, None, trans, sensors, active, encoding)


class DetectionStudy:

    def __init__(self, args: argparse.Namespace, layout: FeatureLayout):
        from coperception.configs import Config, ConfigGlobal
        from coperception.datasets import V2XSimDet

        roots = [
            str(args.dataset_root / args.split / f"agent{agent}")
            for agent in range(1, 6)
        ]
        config = Config("train", binary=True, only_det=True)
        global_config = ConfigGlobal("train", binary=True, only_det=True)
        config.flag = "disco"
        config.inference = "activated"
        config.split = "test"
        self.dataset = V2XSimDet(
            dataset_roots=roots,
            config=config,
            config_global=global_config,
            split="val",
            val=True,
            bound="lowerbound",
            kd_flag=False,
            rsu=False,
        )
        model_class = build_masked_detection_class()
        self.model = model_class(
            config,
            layer=3,
            kd_flag=False,
            num_agent=5,
            compress_level=0,
            only_v2i=False,
        ).to(args.device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint_state(checkpoint), strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.config = config
        self.layout = layout
        self.device = torch.device(args.device)

    def prepare(self, index: int):
        entries = self.dataset[index]
        bev = torch.stack([torch.as_tensor(entry[0]) for entry in entries], dim=0).to(
            self.device, dtype=torch.float32
        )
        anchors = torch.stack([torch.as_tensor(entry[5]) for entry in entries]).to(
            self.device, dtype=torch.float32
        )
        trans = (
            torch.stack([torch.as_tensor(entry[11]) for entry in entries], dim=0)
            .unsqueeze(0)
            .to(self.device)
        )
        sensors = (
            torch.stack([torch.as_tensor(entry[10]) for entry in entries])
            .reshape(1, -1)
            .to(self.device)
        )
        sensors = sensors - 1
        active = int(sensors[0, 0].item())
        encoding = self.model.encode_for_communication(bev, batch_size=1)
        data = {"anchors": anchors}
        return (None, data, trans, sensors, active, encoding)
