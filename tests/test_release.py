import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download

from emcop.checkpoints import REPO_ID, REVISION, resolve_checkpoints
from emcop.run import ROOT, initialize, load_policy, summarize
from emcop.motion_model_io import load_cmp_model
from emcop.planner import load_three_task_planner
from emcop.rules import UpdateSkipping
from emcop.propose_rules import fit_candidates, propose


class ReleaseTests(unittest.TestCase):
    def test_offline_rule_proposals(self):
        import httpx
        from openai import OpenAI

        evidence = json.loads((ROOT / "configs/rule_trials.json").read_text())
        train = set(json.loads((ROOT / "configs/splits.json").read_text())["train"])
        proposal_scenes = set(evidence["proposal_scenes"])
        fitting_scenes = set(evidence["fitting_scenes"])
        self.assertTrue(proposal_scenes.isdisjoint(fitting_scenes))
        self.assertTrue((proposal_scenes | fitting_scenes) <= train)
        rows = [r for r in evidence["trials"] if r["scene"] in proposal_scenes]
        def handle(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer unit-test-only")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "gpt-6-astra")
            self.assertIs(payload["store"], False)
            self.assertNotIn(b"unit-test-only", request.content)
            text, image = payload["messages"][1]["content"]
            self.assertEqual(json.loads(text["text"])["paired_training_trials"], rows)
            self.assertTrue(image["image_url"]["url"].startswith("data:image/png;base64,"))
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": payload["model"], "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"proposals":[]}'},
                }],
            })

        transport = httpx.MockTransport(handle)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "unit-test-only"}, clear=True), patch(
            "openai.OpenAI",
            side_effect=lambda **kw: OpenAI(http_client=httpx.Client(transport=transport), **kw),
        ):
            self.assertEqual(propose(rows), [])
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY"):
                propose(rows)
        self.assertEqual(fit_candidates([], [], set()), [])

    def test_checkpoint_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(b"invalid")
            with patch("emcop.checkpoints.hf_hub_download", return_value=str(path)):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    resolve_checkpoints()

    def test_frozen_checkpoints(self):
        with patch("emcop.checkpoints.hf_hub_download", wraps=hf_hub_download) as fetch:
            frozen, config = resolve_checkpoints(
                include_policy=False, include_rules=False
            )
            self.assertEqual(
                set(frozen), {"detection", "segmentation", "motion", "planner"}
            )
            self.assertEqual(fetch.call_count, len(frozen) + 1)
            fetch.assert_any_call(REPO_ID, "config.json", revision=REVISION)
            for name in frozen:
                fetch.assert_any_call(
                    REPO_ID, config["weights"][name], revision=REVISION
                )

    def test_policy_and_planner(self):
        torch.set_num_threads(1)
        cpu = torch.device("cpu")
        ck, config = resolve_checkpoints()
        state = load_policy(ck["policy"], config["policy"])
        actor, _, head = initialize(cpu)
        actor.load_state_dict(state["actor"])
        head.load_state_dict(state["motion_head"])
        logits, rates, h = actor(
            torch.zeros(26),
            torch.zeros(32, 31),
            torch.arange(2).repeat_interleave(16),
            torch.ones(32, dtype=torch.long),
            actor.initial_state(cpu),
        )
        self.assertEqual((len(logits), tuple(rates.shape)), (32, (2, 1, 5)))
        self.assertTrue(torch.isfinite(h).all())
        planner = load_three_task_planner(ck["planner"], config["planner"], cpu)
        load_cmp_model(ck["motion"], config["motion"], cpu)
        speed, cmd = torch.tensor([3.0]), torch.tensor([1])
        with torch.no_grad():
            base = planner.forward_base_detailed(torch.zeros(1, 13, 32, 32), speed, cmd)
            full = planner.forward_from_base(
                base,
                torch.ones(1, 8, 32, 32),
                speed,
                cmd,
                torch.ones(1, 2),
                torch.tensor([True]),
            )
        self.assertEqual(tuple(full.trajectory.shape), (1, 15, 2))
        self.assertTrue(torch.isfinite(full.trajectory).all())

    def test_fresh_copy_and_history(self):
        rules = UpdateSkipping(
            json.loads((ROOT / "checkpoints/rules.json").read_text())
        )
        obs = torch.zeros(26)
        obs[18] = 0.6
        candidates = torch.zeros(32, 31)
        candidates[:, 21] = 1
        candidates[0, 23] = 1
        masks = {
            k: torch.ones(2, 16, dtype=torch.bool)
            for k in ("detection", "segmentation")
        }
        motion = (
            torch.zeros(16),
            torch.zeros(1, 5),
            torch.ones(16, dtype=torch.long),
            torch.ones(2, 16),
        )
        for t in range(85):
            out = rules.filter(
                t,
                obs,
                candidates,
                masks,
                torch.arange(32),
                torch.arange(2).repeat_interleave(16),
                torch.ones(32, dtype=torch.long),
                torch.arange(16).repeat(2),
                2,
                motion,
            )
            self.assertTrue(out["detection"][1, 0])
            self.assertEqual(
                (int(out["detection"][1].sum()), int(out["segmentation"][1].sum())),
                (10, 13) if 15 <= t < 75 else (16, 16),
            )

    def test_volume_uses_total_bytes(self):
        item = {
            "local": {"ade": 1.0},
            "all_on": {"ade": 0.5},
            "policy": {"ade": 0.6, "collision_rate": 0.1},
        }
        metrics = summarize(
            [
                dict(item, transmitted_bytes=2, all_on_bytes=10),
                dict(item, transmitted_bytes=30, all_on_bytes=90),
            ]
        )
        self.assertAlmostEqual(metrics["retained_gain_percent"], 80)
        self.assertEqual(metrics["volume_percent"], 32)
