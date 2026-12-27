"""Offline MDX regression tests. Run with python -m unittest discover -s tests."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from app import config, pipeline, separators


@patch.object(config, "SEPARATOR", "mdx")
class DeviceTests(unittest.TestCase):
    def test_native_mac_selects_coreml_once(self):
        with patch.object(config, "MDX_DEVICE", "auto"), \
             patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"), \
             patch.object(pipeline, "_checked_coreml") as check:
            pipe = pipeline.RealPipeline()
            self.assertIs(pipe.separator(), check.return_value)
            self.assertIs(pipe.separator(), check.return_value)
            check.assert_called_once()

    def test_cpu_and_non_apple_paths_skip_coreml(self):
        for device, system, arch in [("CPU", "Darwin", "arm64"), ("auto", "Darwin", "x86_64"),
                                     ("auto", "Linux", "arm64"), ("auto", "Windows", "AMD64")]:
            with self.subTest(device=device, system=system, arch=arch), \
                 patch.object(config, "MDX_DEVICE", device), patch("platform.system", return_value=system), \
                 patch("platform.machine", return_value=arch), patch.object(pipeline, "_checked_coreml") as check, \
                 patch.object(separators, "MDXSeparator") as mdx, patch.dict("sys.modules", {"openvino": Mock()}):
                import openvino
                openvino.Core.return_value.available_devices = ["CPU"]
                self.assertIs(pipeline.RealPipeline().separator(), mdx.return_value)
                check.assert_not_called()
                self.assertEqual(mdx.call_args.kwargs["device"], "CPU")

    def test_bad_coreml_comparison_uses_openvino(self):
        gpu, ref, fallback = Mock(), Mock(), Mock()
        gpu.separate.return_value = (np.zeros(8), None)
        ref.separate.return_value = (np.ones(8), None)
        with patch.object(config, "MDX_DEVICE", "coreml"), \
             patch.object(separators, "MDXSeparator", side_effect=[gpu, ref, fallback]) as mdx, \
             self.assertLogs("karaoke.pipeline", "WARNING") as logs:
            self.assertIs(pipeline.RealPipeline().separator(), fallback)
            self.assertIn("differs from CPU", logs.output[0])
            self.assertEqual(mdx.call_args.kwargs, {"backend": "openvino", "device": "CPU"})

    def test_runtime_failure_retries_and_keeps_cpu(self):
        pipe = pipeline.RealPipeline()
        pipe._demucs = Mock()
        pipe._demucs.separate.side_effect = separators.CoreMLInferenceError("failed chunk")
        job = SimpleNamespace(vocals_only=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(separators, "MDXSeparator") as cpu, \
             self.assertLogs("karaoke.pipeline", "WARNING"):
            out = Path(tmp)
            sf.write(out / "audio.wav", np.full((100, 2), 0.25), 44100)
            (out / "instrumental.mp3").write_bytes(b"playing")
            cpu.return_value.separate.side_effect = lambda mix, progress: (mix, mix * 0)
            pipe.separate(job, out)
            self.assertIs(pipe.separator(), cpu.return_value)
            self.assertEqual((out / "instrumental.mp3").read_bytes(), b"playing")
            np.testing.assert_array_equal(sf.read(out / "vocals.wav")[0], 0.25)


class SeparatorTests(unittest.TestCase):
    def make_separator(self, device="COREML", batch=1):
        with patch.object(separators, "ensure_mdx_model"), \
             patch("onnxruntime.get_available_providers", return_value=["CoreMLExecutionProvider"]), \
             patch("onnxruntime.InferenceSession") as session:
            session.return_value.get_providers.return_value = ["CoreMLExecutionProvider"]
            return separators.MDXSeparator(backend="onnxruntime", device=device, batch=batch)

    def test_provider_silently_dropped(self):
        with patch.object(separators, "ensure_mdx_model"), \
             patch("onnxruntime.get_available_providers", return_value=["CoreMLExecutionProvider"]), \
             patch("onnxruntime.InferenceSession") as session:
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "initialize Core ML"):
                separators.MDXSeparator(backend="onnxruntime", device="COREML")

    def test_invalid_outputs_request_cpu_retry(self):
        sep = self.make_separator()
        for result in (np.full(4, np.nan), np.zeros(3)):
            sep._sess.run.return_value = [result]
            with self.assertRaises(separators.CoreMLInferenceError):
                sep._model(np.zeros(4))

    def test_chunk_boundaries_and_partial_batches(self):
        sep = self.make_separator("CPU", batch=2)
        sep._stft = sep._model = sep._istft = lambda x: x
        for n in (1, sep.gen, sep.gen * 2, sep.gen * 2 + 13):
            mix = np.random.default_rng(7).standard_normal((2, n), dtype=np.float32)
            progress = []
            vocals, backing = sep.separate(mix, progress.append)
            np.testing.assert_array_equal(vocals, mix * sep.compensate)
            np.testing.assert_array_equal(backing, mix - vocals)
            self.assertEqual(len(progress), (n + 2 * sep.gen - 1) // (2 * sep.gen))
            self.assertEqual(progress[-1], 1.0)
