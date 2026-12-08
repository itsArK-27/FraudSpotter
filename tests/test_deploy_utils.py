"""Unit tests for WP-7: HF Hub fallback in src/utils.py and deployment configs."""

import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_hf_repo_id, resolve_model_dir
import app.demo as demo


class TestResolveModelDir(unittest.TestCase):
    def _make_cfg(self, base_dir: Path) -> dict:
        return {
            "models": {
                "bert": {"output_dir": str(base_dir / "bert")},
                "distilbert": {"output_dir": str(base_dir / "distilbert")},
            }
        }

    def test_local_checkpoint_returned_as_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ckpt = base / "distilbert" / "kaggle" / "best_model"
            ckpt.mkdir(parents=True)
            cfg = self._make_cfg(base)

            with patch.dict(os.environ, {"HF_MODEL_NAMESPACE": "ignored-user"}, clear=False):
                resolved = resolve_model_dir(cfg, "distilbert", "kaggle")

            self.assertIsInstance(resolved, Path)
            self.assertEqual(resolved, ckpt)
            self.assertTrue(resolved.exists())

    def test_missing_local_without_hf_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            env_patch = {
                "HF_MODEL_NAMESPACE": "",
                "FRAUDSPOTTER_HF_REPO_DISTILBERT_KAGGLE": "",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                with self.assertRaises(FileNotFoundError):
                    resolve_model_dir(cfg, "distilbert", "kaggle")

    def test_hf_namespace_fallback_uses_snapshot_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = self._make_cfg(base / "models")
            fake_cache = base / "hf_cache" / "snap1"
            fake_cache.mkdir(parents=True)

            env_patch = {
                "HF_MODEL_NAMESPACE": "testuser/",
                "FRAUDSPOTTER_HF_REPO_DISTILBERT_KAGGLE": "",
                "HF_TOKEN": "",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                with patch("huggingface_hub.snapshot_download", return_value=str(fake_cache)) as mock_dl:
                    resolved = resolve_model_dir(cfg, "distilbert", "kaggle")

            mock_dl.assert_called_once_with(
                repo_id="testuser/fraudspotter-distilbert-kaggle",
                token=None,
            )
            self.assertIsInstance(resolved, Path)
            self.assertEqual(resolved, fake_cache)
            self.assertTrue(resolved.exists())

    def test_explicit_repo_env_overrides_namespace_and_uses_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = self._make_cfg(base / "models")
            fake_cache = base / "hf_cache" / "snap2"
            fake_cache.mkdir(parents=True)

            env_patch = {
                "HF_MODEL_NAMESPACE": "fallbackuser",
                "FRAUDSPOTTER_HF_REPO_BERT_LIAR": "customorg/my-bert-liar",
                "HF_TOKEN": "hf_secret_token",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                repo_id = get_hf_repo_id(cfg, "bert", "liar")
                self.assertEqual(repo_id, "customorg/my-bert-liar")

                with patch("huggingface_hub.snapshot_download", return_value=str(fake_cache)) as mock_dl:
                    resolved = resolve_model_dir(cfg, "bert", "liar")

            mock_dl.assert_called_once_with(
                repo_id="customorg/my-bert-liar",
                token="hf_secret_token",
            )
            self.assertEqual(resolved, fake_cache)

    def test_snapshot_download_failure_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            env_patch = {"HF_MODEL_NAMESPACE": "testuser"}
            with patch.dict(os.environ, env_patch, clear=False):
                with patch("huggingface_hub.snapshot_download", side_effect=RuntimeError("404 Not Found")):
                    with self.assertRaises(FileNotFoundError):
                        resolve_model_dir(cfg, "bert", "kaggle")

    def test_demo_check_available_models_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = self._make_cfg(base / "models")
            fake_cache = base / "hf_cache" / "distilbert_kaggle"
            fake_cache.mkdir(parents=True)

            def fake_download(repo_id: str, token=None):
                if repo_id.endswith("distilbert-kaggle"):
                    return str(fake_cache)
                raise RuntimeError("Repo not published")

            with patch.dict(os.environ, {"HF_MODEL_NAMESPACE": "testuser"}, clear=False):
                with patch("huggingface_hub.snapshot_download", side_effect=fake_download):
                    avail = demo.check_available_models(cfg)

            self.assertEqual(
                avail,
                {
                    "distilbert_kaggle": True,
                    "distilbert_liar": False,
                    "bert_kaggle": False,
                    "bert_liar": False,
                },
            )

    def test_relative_output_dir_resolves_from_non_root_cwd(self):
        cfg = {
            "models": {
                "distilbert": {"output_dir": "models/distilbert"},
                "bert": {"output_dir": "models/bert"},
            }
        }
        expected = PROJECT_ROOT / "models" / "distilbert" / "kaggle" / "best_model"
        if not expected.exists():
            self.skipTest("Local distilbert_kaggle checkpoint not present")

        old_cwd = os.getcwd()
        try:
            os.chdir(str(PROJECT_ROOT / "app"))
            resolved = resolve_model_dir(cfg, "distilbert", "kaggle")
            self.assertEqual(resolved.resolve(), expected.resolve())
        finally:
            os.chdir(old_cwd)


class TestDeploymentConfigs(unittest.TestCase):
    def test_render_yaml_valid(self):
        data = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
        self.assertIn("services", data)
        svc = data["services"][0]
        self.assertEqual(svc["name"], "fraudspotter")
        self.assertEqual(svc["runtime"], "docker")
        self.assertEqual(svc["healthCheckPath"], "/api/health")

    def test_railway_toml_valid(self):
        with open(PROJECT_ROOT / "railway.toml", "rb") as f:
            data = tomllib.load(f)
        self.assertEqual(data["build"]["builder"], "dockerfile")
        self.assertEqual(data["deploy"]["healthcheckPath"], "/api/health")
        self.assertEqual(data["services"][0]["name"], "fraudspotter")


if __name__ == "__main__":
    unittest.main(verbosity=2)
