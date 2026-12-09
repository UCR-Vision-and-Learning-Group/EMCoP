import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from emcop.constraints import selection_score
from emcop.run import ROOT, train_policy


class TrainingTests(unittest.TestCase):
    def test_validation_checkpoints_and_stopping(self):
        cfg = json.loads((ROOT / "configs/policy.json").read_text())
        splits = {"train": [1], "val": [2, 3], "test": [4]}
        volumes = {2: 0.50, 4: 0.45, 6: 0.4495, 8: 0.40, 10: 0.40, 12: 0.41}
        for cap, last, best in [(7, 7, 4), (20, 12, 8)]:
            with self.subTest(cap=cap), TemporaryDirectory() as tmp:
                output = Path(tmp)
                actor, head, critic = [torch.nn.Linear(1, 1) for _ in range(3)]
                updates, validations = [], []

                def replay(split, scene, prices):
                    self.assertIn(scene, splits[split])
                    self.assertNotEqual(split, "test")
                    if split == "train":
                        updates.append(scene)
                        self.assertTrue(actor.training and head.training)
                    else:
                        validations.append((len(updates), scene))
                        self.assertFalse(actor.training or head.training)
                        self.assertTrue(torch.is_inference_mode_enabled())
                    metrics = {"ade": 0.5, "collision_rate": 0.0}
                    return {
                        "local": dict(metrics, ade=1.0),
                        "all_on": metrics,
                        "policy": metrics,
                        "mean_fraction_of_all_on_volume": volumes.get(
                            len(updates), 1.0
                        ),
                    }, []

                schedule = dict(
                    cfg,
                    updates=cap,
                    minimum_updates=2,
                    evaluation_interval=2,
                    patience_evaluations=2,
                )
                with patch("emcop.run.ppo_update") as ppo, patch(
                    "emcop.run.aggregate_scene_reports",
                    side_effect=lambda reports: reports[0],
                ), redirect_stdout(io.StringIO()):
                    train_policy(
                        actor, head, critic, splits, replay, schedule, 0, output
                    )

                self.assertEqual(ppo.call_count, last)
                self.assertEqual(
                    validations,
                    [(u, s) for u in range(2, last + 1, 2) for s in splits["val"]],
                )
                self.assertEqual(
                    torch.load(output / "policy.pt", weights_only=True)["update"], best
                )
                self.assertEqual(
                    torch.load(output / "latest_policy.pt", weights_only=True)[
                        "update"
                    ],
                    last,
                )
                for update, _ in validations[::2]:
                    directory = output / "validation" / f"update_{update:05d}"
                    self.assertEqual(
                        torch.load(directory / "policy.pt", weights_only=True)[
                            "update"
                        ],
                        update,
                    )
                    result = json.loads((directory / "metrics.json").read_text())
                    self.assertEqual(result["improved"], update in (2, 4, 8))

    def test_selection_penalizes_quality_violations(self):
        cfg = json.loads((ROOT / "configs/policy.json").read_text())
        metrics = {"ade": 0.6, "collision_rate": 0.1}
        report = {
            "local": dict(metrics, ade=0.7),
            "all_on": metrics,
            "policy": metrics.copy(),
            "mean_fraction_of_all_on_volume": 0.33,
        }
        self.assertAlmostEqual(selection_score(report, cfg), 0.33)
        report["policy"]["collision_rate"] += 0.02
        self.assertAlmostEqual(selection_score(report, cfg), 10_000.33)
        report["local"] = metrics.copy()
        report["policy"] = dict(metrics, ade=0.63)
        self.assertAlmostEqual(selection_score(report, cfg), 1_900_000.33)
