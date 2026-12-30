import os
import hashlib
import json
import platform
import stat
import subprocess
import contextlib
import io
import sys
import tempfile
import tarfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.strata_kaggle import (
    _cached_model_path,
    _copy_verified,
    _sha256,
    _upload_create_or_version,
    _version_output,
    context_window_to_tokens,
    find_attached_dataset,
    health_ready,
    kaggle_env,
    opencode_config_snippet,
    redact,
    restore_model_cache,
    restore_runtime_cache,
    run_streaming,
    safe_extract_runtime,
    upload_model_cache,
    verify_public_endpoint,
)


class _FakeResponse:
    """Minimal requests.Response stand-in for endpoint verification tests."""

    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = ""

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        return self._payload


def _runtime_dataset(dataset, payload=b"runtime-archive-bytes", manifest=None):
    """Write a runtime-cache dataset with an archive plus its matching checksum."""
    archive = dataset / "strata-runtime-cache.bin"
    archive.write_bytes(payload)
    (dataset / "strata-runtime-cache.bin.sha256").write_text(
        _sha256(archive) + "  strata-runtime-cache.bin\n", encoding="utf-8")
    if manifest is not None:
        (dataset / "runtime-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return archive


class StrataKaggleTests(unittest.TestCase):
    def test_redacts_strata_key(self):
        text = "API key sk-strata-very-secret123\n"
        self.assertIn("sk-strata-<redacted>", redact(text))
        self.assertNotIn("very-secret123", redact(text))

    def test_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "f"
            path.write_bytes(b"hello")
            self.assertEqual(_sha256(path), hashlib.sha256(b"hello").hexdigest())

    def test_runtime_extractor_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "bad.tar"
            with tarfile.open(archive, "w:") as tf:
                info = tarfile.TarInfo("../evil")
                info.size = 1
                tf.addfile(info, io.BytesIO(b"x"))
            with self.assertRaises(RuntimeError):
                safe_extract_runtime(archive, td_path / "out")
            self.assertFalse((td_path / "evil").exists())

    def test_runtime_extractor_rejects_cross_tree_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "cross-tree.tar"
            with tarfile.open(archive, "w:") as tf:
                info = tarfile.TarInfo("terminal/escape")
                info.type = tarfile.SYMTYPE
                info.linkname = "../../components/engine"
                tf.addfile(info)
            with self.assertRaises(RuntimeError):
                safe_extract_runtime(archive, td_path / "out")


    def test_runtime_extractor_rewrites_internal_absolute_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            runtime_root = td_path / "strata-root"
            archive = td_path / "runtime.tar"
            with tarfile.open(archive, "w:") as tf:
                for directory in (
                    "terminal/0.2.6",
                    "terminal/0.2.6/bin",
                ):
                    info = tarfile.TarInfo(directory)
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)

                binary = tarfile.TarInfo("terminal/0.2.6/bin/strata")
                payload = b"strata-binary"
                binary.size = len(payload)
                tf.addfile(binary, io.BytesIO(payload))

                link = tarfile.TarInfo("terminal/current")
                link.type = tarfile.SYMTYPE
                link.linkname = str(runtime_root / "terminal" / "0.2.6")
                tf.addfile(link)

            destination = td_path / "staging"
            with patch("scripts.strata_kaggle.STRATA_ROOT", runtime_root):
                safe_extract_runtime(archive, destination)

            current = destination / "terminal" / "current"
            self.assertTrue(current.is_symlink())
            self.assertEqual(os.readlink(current), "0.2.6")
            self.assertEqual(
                (current / "bin" / "strata").read_bytes(),
                b"strata-binary",
            )

    def test_runtime_extractor_rejects_external_absolute_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "external-link.tar"
            with tarfile.open(archive, "w:") as tf:
                link = tarfile.TarInfo("terminal/escape")
                link.type = tarfile.SYMTYPE
                link.linkname = "/etc/passwd"
                tf.addfile(link)

            with patch("scripts.strata_kaggle.STRATA_ROOT", td_path / "strata-root"):
                with self.assertRaisesRegex(RuntimeError, "Unsafe absolute link"):
                    safe_extract_runtime(archive, td_path / "out")

    def test_cached_model_path_selects_expected_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "models" / "gyro-Gyro-S"
            model_dir.mkdir(parents=True)
            (model_dir / "model.gguf").write_bytes(b"model")
            found = _cached_model_path(root, "gyro", "gyro-s")
            self.assertEqual(found, model_dir)


    def test_run_streaming_prints_subprocess_output(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = run_streaming(
                [sys.executable, "-c", "print('progress-visible'); print('done')"],
                timeout=10,
            )
        self.assertIn("progress-visible", buffer.getvalue())
        self.assertIn("done", result.stdout)


    def test_run_streaming_reports_heartbeat(self):
        with tempfile.TemporaryDirectory() as td:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                result = run_streaming(
                    [sys.executable, "-c", "import time; time.sleep(0.7)"],
                    timeout=10,
                    heartbeat_interval=0.1,
                    heartbeat_label="test launch",
                    progress_paths=[Path(td)],
                )
            self.assertEqual(result.returncode, 0)
            self.assertIn("test launch still running", buffer.getvalue())
            self.assertIn("0.00 GiB", buffer.getvalue())


    def test_copy_verified_reports_byte_progress_events(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.bin"
            dst = root / "dest.bin"
            payload = b"progress-bytes-123"
            src.write_bytes(payload)
            events = []

            _copy_verified(
                src,
                dst,
                lambda amount, path, event: events.append((amount, path, event)),
            )

            self.assertEqual(dst.read_bytes(), payload)
            self.assertEqual(
                sum(amount for amount, _path, event in events if event == "progress"),
                len(payload),
            )
            self.assertEqual(events[0][2], "start")
            self.assertEqual(events[-1][2], "complete")

    def test_restore_model_cache_copy_mode_reports_byte_progress(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_root = root / "input" / "datasets"
            dataset = input_root / "test-owner" / "strata-model-gyro-gyro-s"
            dataset.mkdir(parents=True)
            payload = b"model-progress-data"
            flattened = dataset / "0001__model.gguf"
            flattened.write_bytes(payload)
            manifest = {
                "format": "devzonex.strata-model-cache.v1",
                "model": {"family": "gyro", "variant": "gyro-s"},
                "files": [{
                    "dataset_name": flattened.name,
                    "relative_path": "models/gyro-Gyro-S/model.gguf",
                    "size": len(payload),
                }],
            }
            (dataset / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            output = io.StringIO()
            with patch("scripts.strata_kaggle.INPUT_ROOT", input_root):
                with contextlib.redirect_stdout(output):
                    restored = restore_model_cache(
                        "test-owner",
                        "strata-model-gyro-gyro-s",
                        root / "local-model",
                        family="gyro",
                        variant="gyro-s",
                        restore_mode="copy",
                    )

            self.assertTrue(restored)
            self.assertIn("Model restore:", output.getvalue())
            self.assertIn("100.0%", output.getvalue())
            self.assertIn("MiB/s", output.getvalue())

    def test_restore_model_cache_symlink_mode_avoids_copy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_root = root / "input" / "datasets"
            dataset = input_root / "test-owner" / "strata-model-gyro-gyro-s"
            dataset.mkdir(parents=True)
            payload = b"model-bytes"
            flattened = dataset / "0001__model.gguf"
            flattened.write_bytes(payload)
            manifest = {
                "format": "devzonex.strata-model-cache.v1",
                "model": {"family": "gyro", "variant": "gyro-s"},
                "files": [{
                    "dataset_name": flattened.name,
                    "relative_path": "models/gyro-Gyro-S/model.gguf",
                    "size": len(payload),
                }],
            }
            (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            target_root = root / "local-model"
            with patch("scripts.strata_kaggle.INPUT_ROOT", input_root):
                restored = restore_model_cache(
                    "test-owner", "strata-model-gyro-gyro-s", target_root,
                    family="gyro", variant="gyro-s", restore_mode="symlink",
                )
            linked = target_root / "models" / "gyro-Gyro-S" / "model.gguf"
            self.assertTrue(restored)
            self.assertTrue(linked.is_symlink())
            self.assertEqual(linked.read_bytes(), payload)
            self.assertEqual(linked.resolve(), flattened.resolve())

    def test_open_code_snippet_has_provider_wrapper_and_no_key(self):
        value = opencode_config_snippet("https://sample.trycloudflare.com", "qwen3.8-flash-next-gyro-gyro-s")
        import json
        parsed = json.loads(value)
        self.assertIn("strata", parsed)
        self.assertEqual(parsed["strata"]["settings"]["apiKey"], "{file:~/.config/opencode/strata-key.txt}")
        self.assertEqual(
            parsed["strata"]["models"]["qwen3.8-flash-next-gyro-gyro-s"]["reasoningEffort"],
            "none",
        )
        self.assertNotIn("sk-strata-", value)


    def test_redacts_bearer_and_kaggle_token_patterns(self):
        text = "Authorization: Bearer abc.def.ghi KAGGLE_API_TOKEN=tok123\n"
        safe = redact(text)
        self.assertNotIn("abc.def.ghi", safe)
        self.assertNotIn("tok123", safe)
        self.assertIn("<redacted>", safe)

    def test_run_streaming_timeout_raises_and_kills_child(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(TimeoutError):
                run_streaming([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)

    def test_version_output_returns_first_nonempty_line(self):
        multi_line = subprocess.CompletedProcess(["x"], 0, "strata 1.2.3\nextra line\n", None)
        with patch("scripts.strata_kaggle.subprocess.run", return_value=multi_line):
            self.assertEqual(_version_output(["x", "--version"]), "strata 1.2.3")
        blank = subprocess.CompletedProcess(["x"], 0, "\n \n", None)
        with patch("scripts.strata_kaggle.subprocess.run", return_value=blank):
            self.assertEqual(_version_output(["x", "--version"]), "")

    def test_find_attached_dataset_exact_match_and_marker_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_root = root / "input" / "datasets"
            exact = input_root / "owner" / "my-slug"
            exact.mkdir(parents=True)
            (exact / "marker.json").write_text("{}", encoding="utf-8")
            nested = input_root / "group" / "owner" / "my-slug-2"
            nested.mkdir(parents=True)
            (nested / "dataset-metadata.json").write_text("{}", encoding="utf-8")
            with patch("scripts.strata_kaggle.INPUT_ROOT", input_root):
                self.assertEqual(find_attached_dataset("owner", "my-slug", "marker.json"), exact)
                self.assertIsNone(find_attached_dataset("owner", "missing", "marker.json"))
                self.assertEqual(find_attached_dataset("owner", "my-slug-2"), nested)

    def test_restore_runtime_cache_requires_checksum(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "input" / "datasets" / "owner" / "strata-runtime-cache"
            dataset.mkdir(parents=True)
            _runtime_dataset(dataset, manifest=None)
            (dataset / "strata-runtime-cache.bin.sha256").unlink()
            with patch("scripts.strata_kaggle.INPUT_ROOT", root / "input" / "datasets"), \
                 patch("scripts.strata_kaggle.STRATA_ROOT", root / "strata-root"), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    restore_runtime_cache("owner", "strata-runtime-cache")
            self.assertFalse((root / "strata-root" / "terminal").exists())

    def test_restore_runtime_cache_rejects_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "input" / "datasets" / "owner" / "strata-runtime-cache"
            dataset.mkdir(parents=True)
            _runtime_dataset(dataset)
            (dataset / "strata-runtime-cache.bin.sha256").write_text(
                "0" * 64 + "  strata-runtime-cache.bin\n", encoding="utf-8")
            with patch("scripts.strata_kaggle.INPUT_ROOT", root / "input" / "datasets"), \
                 patch("scripts.strata_kaggle.STRATA_ROOT", root / "strata-root"), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    restore_runtime_cache("owner", "strata-runtime-cache")
            self.assertFalse((root / "strata-root" / "terminal").exists())

    def test_restore_runtime_cache_reuses_matching_install(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "input" / "datasets" / "owner" / "strata-runtime-cache"
            dataset.mkdir(parents=True)
            manifest = {"format": "devzonex.strata-runtime-cache.v1",
                        "strata_version": "0.2.6", "machine": platform.machine(),
                        "gpu_names": [], "engine_dirs": ["fake-engine"]}
            _runtime_dataset(dataset, manifest=manifest)
            strata_root = root / "strata-root"
            (strata_root / "components" / "engine" / "fake-engine").mkdir(parents=True)
            strata_bin = root / "bin" / "strata"
            strata_bin.parent.mkdir(parents=True)
            strata_bin.write_bytes(b"#!/bin/sh\n")
            output = io.StringIO()
            with patch("scripts.strata_kaggle.INPUT_ROOT", root / "input" / "datasets"), \
                 patch("scripts.strata_kaggle.STRATA_ROOT", strata_root), \
                 patch("scripts.strata_kaggle.STRATA_BIN", strata_bin), \
                 patch("scripts.strata_kaggle._version_output", return_value="0.2.6"), \
                 patch("shutil.which", return_value=str(strata_bin)), \
                 contextlib.redirect_stdout(output):
                restored = restore_runtime_cache("owner", "strata-runtime-cache")
            self.assertTrue(restored)
            # Nothing was extracted over the busy installation.
            self.assertFalse((strata_root / "terminal").exists())
            self.assertNotIn("Runtime cache restore completed", output.getvalue())

    def test_restore_runtime_cache_extracts_replaces_and_links(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "input" / "datasets" / "owner" / "strata-runtime-cache"
            dataset.mkdir(parents=True)
            strata_root = root / "strata-root"
            strata_bin = root / "bin" / "strata"
            cloudflared_bin = root / "bin" / "cloudflared"
            strata_bin.parent.mkdir(parents=True)
            # A stale tools entry that is a directory must be replaced, not crash on unlink().
            (strata_root / "tools" / "cloudflared").mkdir(parents=True)

            archive = dataset / "strata-runtime-cache.bin"
            payload = b"#!/bin/sh\necho strata\n"
            with tarfile.open(archive, "w:") as tf:
                for directory in ("terminal/0.2.6", "terminal/0.2.6/bin",
                                  "components/engine/fake-engine"):
                    info = tarfile.TarInfo(directory)
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)
                binary = tarfile.TarInfo("terminal/0.2.6/bin/strata")
                binary.size = len(payload)
                binary.mode = 0o755
                tf.addfile(binary, io.BytesIO(payload))
                component = tarfile.TarInfo("components/engine/fake-engine/engine.bin")
                component.size = len(payload)
                tf.addfile(component, io.BytesIO(payload))
                link = tarfile.TarInfo("terminal/current")
                link.type = tarfile.SYMTYPE
                link.linkname = str(strata_root / "terminal" / "0.2.6")
                tf.addfile(link)
                tool = tarfile.TarInfo("tools/cloudflared")
                tool.size = len(payload)
                tool.mode = 0o755
                tf.addfile(tool, io.BytesIO(payload))
            (dataset / "strata-runtime-cache.bin.sha256").write_text(
                _sha256(archive) + "  strata-runtime-cache.bin\n", encoding="utf-8")

            with patch("scripts.strata_kaggle.INPUT_ROOT", root / "input" / "datasets"), \
                 patch("scripts.strata_kaggle.STRATA_ROOT", strata_root), \
                 patch("scripts.strata_kaggle.STRATA_BIN", strata_bin), \
                 patch("scripts.strata_kaggle.CLOUDFLARED_BIN", cloudflared_bin), \
                 patch("scripts.strata_kaggle.run_command",
                       return_value=subprocess.CompletedProcess([], 0)), \
                 patch("shutil.which", return_value=None), \
                 patch.dict(os.environ), \
                 contextlib.redirect_stdout(io.StringIO()):
                restored = restore_runtime_cache("owner", "strata-runtime-cache")

            self.assertTrue(restored)
            self.assertEqual(
                (strata_root / "terminal" / "current" / "bin" / "strata").read_bytes(), payload)
            self.assertTrue(
                (strata_root / "components" / "engine" / "fake-engine" / "engine.bin").is_file())
            self.assertTrue((strata_root / "tools" / "cloudflared").is_file())
            self.assertTrue(cloudflared_bin.is_symlink())
            self.assertEqual(
                os.readlink(strata_bin),
                str(strata_root / "terminal" / "current" / "bin" / "strata"))
            self.assertFalse((strata_root.parent / "strata-restore-staging").exists())

    def test_restore_model_cache_rejects_unsafe_dataset_name(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "input" / "datasets" / "owner" / "model-cache"
            dataset.mkdir(parents=True)
            (dataset / "manifest.json").write_text(json.dumps({
                "format": "devzonex.strata-model-cache.v1",
                "model": {"family": "gyro", "variant": "gyro-s"},
                "files": [{"dataset_name": "../outside.gguf",
                           "relative_path": "models/m/model.gguf", "size": 5}],
            }), encoding="utf-8")
            with patch("scripts.strata_kaggle.INPUT_ROOT", root / "input" / "datasets"), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "dataset_name"):
                    restore_model_cache("owner", "model-cache", root / "local",
                                        family="gyro", variant="gyro-s", restore_mode="copy")
            self.assertFalse((root / "local" / "models").exists())

    def test_upload_create_or_version_creates_new_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            created = subprocess.CompletedProcess(["kaggle"], 0, "Dataset is being created\n", None)
            with patch("scripts.strata_kaggle.run_streaming", return_value=created) as fake, \
                 contextlib.redirect_stdout(io.StringIO()):
                _upload_create_or_version(Path(td) / "stage", "me", "my-slug", {}, "msg")
            self.assertEqual(fake.call_count, 1)
            self.assertEqual(fake.call_args[0][0][:3], ["kaggle", "datasets", "create"])

    def test_upload_create_or_version_falls_back_to_new_version(self):
        with tempfile.TemporaryDirectory() as td:
            conflict = subprocess.CompletedProcess(
                ["kaggle"], 0, "409 Client Error: slug already in use by a dataset\n", None)
            versioned = subprocess.CompletedProcess(["kaggle"], 0, "Upload successful\n", None)
            with patch("scripts.strata_kaggle.run_streaming",
                       side_effect=[conflict, versioned]) as fake, \
                 contextlib.redirect_stdout(io.StringIO()):
                _upload_create_or_version(Path(td) / "stage", "me", "my-slug", {}, "msg")
            self.assertEqual(fake.call_count, 2)
            self.assertEqual(fake.call_args[0][0][:3], ["kaggle", "datasets", "version"])

    def test_upload_model_cache_requires_license_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            with contextlib.redirect_stdout(io.StringIO()):
                uploaded = upload_model_cache(Path(td), "me", "slug", "gyro", "gyro-s",
                                              env={}, license_confirmed=False)
            self.assertFalse(uploaded)

    def test_verify_public_endpoint_rejects_missing_auth_enforcement(self):
        fake_requests = types.SimpleNamespace(
            get=lambda url, **kwargs: _FakeResponse(200, {"data": []}))
        with patch("scripts.strata_kaggle._read_key", return_value="sk-strata-test"), \
             patch.dict(sys.modules, {"requests": fake_requests}):
            with self.assertRaisesRegex(RuntimeError, "expected 401/403"):
                verify_public_endpoint("https://demo.trycloudflare.com")

    def test_verify_public_endpoint_runs_authenticated_generation(self):
        unauth = _FakeResponse(403, {})
        models = _FakeResponse(200, {"data": [{"id": "model-x"}]})

        def fake_get(url, **kwargs):
            if url.endswith("/v1/models") and kwargs.get("headers"):
                return models
            if url.endswith("/v1/models"):
                return unauth
            raise AssertionError("unexpected GET " + url)

        def fake_post(url, **kwargs):
            return _FakeResponse(200, {"choices": [{"message": {"content": "Strata OK"}}]})

        fake_requests = types.SimpleNamespace(get=fake_get, post=fake_post)
        with patch("scripts.strata_kaggle._read_key", return_value="sk-strata-test"), \
             patch.dict(sys.modules, {"requests": fake_requests}), \
             contextlib.redirect_stdout(io.StringIO()):
            result = verify_public_endpoint("https://demo.trycloudflare.com",
                                            expected_model="model-x")
        self.assertEqual(result["model_id"], "model-x")
        self.assertEqual(result["unauthenticated_status"], 403)
        self.assertEqual(result["authenticated_status"], 200)

    def test_health_ready_single_standard(self):
        self.assertTrue(health_ready({"loaded": True, "api_key": "sk"}))
        self.assertFalse(health_ready({"loaded": True}))
        self.assertFalse(health_ready({"loaded": True, "api_key": False}))
        self.assertFalse(health_ready({}))

    def test_context_window_to_tokens(self):
        self.assertEqual(context_window_to_tokens("32k"), 32768)
        self.assertEqual(context_window_to_tokens("128K"), 131072)
        self.assertEqual(context_window_to_tokens("1m"), 1048576)
        self.assertEqual(context_window_to_tokens("8192"), 8192)
        self.assertEqual(context_window_to_tokens("unknown"), 32768)

    def test_opencode_snippet_reflects_context_and_vision(self):
        value = opencode_config_snippet("https://demo.trycloudflare.com/", "model-x",
                                        context_limit=65536, vision=True)
        parsed = json.loads(value)
        settings = parsed["strata"]["settings"]
        self.assertEqual(settings["baseURL"], "https://demo.trycloudflare.com/v1")
        entry = parsed["strata"]["models"]["model-x"]
        self.assertEqual(entry["limit"]["context"], 65536)
        self.assertEqual(entry["capabilities"]["input"], ["text", "image"])

    def _fake_secrets_module(self, token="KGAT_" + "a" * 32):
        module = types.ModuleType("kaggle_secrets")

        class FakeSecretsClient:
            def get_secret(self, label):
                if label != "KAGGLE_API_TOKEN":
                    raise AssertionError("unexpected secret label " + label)
                return token

        module.UserSecretsClient = FakeSecretsClient
        return module

    def test_kaggle_env_resolves_placeholder_username_from_token(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            token = "KGAT_" + "a" * 32
            response = _FakeResponse(200, {"active": True, "username": "real-owner"})
            output = io.StringIO()
            with patch.dict(sys.modules, {"kaggle_secrets": self._fake_secrets_module(token)}), \
                 patch("scripts.strata_kaggle.KAGGLE_HOME", root / "home"), \
                 patch("scripts.strata_kaggle.WORKING", root / "work"), \
                 patch("requests.post", return_value=response) as fake_post, \
                 patch.dict(os.environ, {}, clear=False), \
                 contextlib.redirect_stdout(output):
                env = kaggle_env("your-kaggle-username")
            self.assertEqual(env["KAGGLE_USERNAME"], "real-owner")
            self.assertEqual(env["HOME"], str(root / "home"))
            self.assertEqual(env["TMPDIR"], str(root / "work" / "tmp"))
            self.assertEqual(env["KAGGLE_CONFIG_DIR"], str(root / "home" / ".kaggle"))
            token_file = root / "home" / ".kaggle" / "access_token"
            self.assertEqual(token_file.read_text(encoding="utf-8"), token + "\n")
            self.assertEqual(stat.S_IMODE(token_file.stat().st_mode), 0o600)
            self.assertEqual(fake_post.call_args.kwargs["json"], {"token": token})
            self.assertEqual(fake_post.call_args.kwargs["headers"]["Authorization"], "Bearer " + token)
            self.assertIn("Resolved Kaggle username", output.getvalue())
            self.assertNotIn(token, output.getvalue())

    def test_kaggle_env_explicit_username_skips_introspection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.dict(sys.modules, {"kaggle_secrets": self._fake_secrets_module()}), \
                 patch("scripts.strata_kaggle.KAGGLE_HOME", root / "home"), \
                 patch("scripts.strata_kaggle.WORKING", root / "work"), \
                 patch("requests.post", side_effect=AssertionError("must not introspect")), \
                 patch.dict(os.environ, {}, clear=False), \
                 contextlib.redirect_stdout(io.StringIO()):
                env = kaggle_env("alice")
            self.assertEqual(env["KAGGLE_USERNAME"], "alice")

    def test_kaggle_env_placeholder_raises_when_token_has_no_active_owner(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inactive = _FakeResponse(200, {"active": False})
            with patch.dict(sys.modules, {"kaggle_secrets": self._fake_secrets_module()}), \
                 patch("scripts.strata_kaggle.KAGGLE_HOME", root / "home"), \
                 patch("scripts.strata_kaggle.WORKING", root / "work"), \
                 patch("requests.post", return_value=inactive), \
                 patch.dict(os.environ, {}, clear=False), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "KAGGLE_USERNAME"):
                    kaggle_env("your-kaggle-username")
            self.assertFalse((root / "home" / ".kaggle" / "access_token").exists())

    def test_runtime_extractor_rewrites_internal_absolute_hardlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            runtime_root = td_path / "strata-root"
            archive = td_path / "runtime.tar"
            payload = b"engine-bytes"
            with tarfile.open(archive, "w:") as tf:
                for directory in ("components/engine", "components/engine/0.2.6"):
                    info = tarfile.TarInfo(directory)
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)
                real = tarfile.TarInfo("components/engine/0.2.6/lib.bin")
                real.size = len(payload)
                tf.addfile(real, io.BytesIO(payload))
                hard = tarfile.TarInfo("components/engine/current-lib")
                hard.type = tarfile.LNKTYPE
                hard.linkname = str(runtime_root / "components" / "engine" / "0.2.6" / "lib.bin")
                tf.addfile(hard)
            destination = td_path / "staging"
            with patch("scripts.strata_kaggle.STRATA_ROOT", runtime_root):
                safe_extract_runtime(archive, destination)
            self.assertEqual(
                (destination / "components" / "engine" / "current-lib").read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
