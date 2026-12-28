"""Exercise the resident audio worker with mock device streams on CPU."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from turbodiffusion.h3.request.x3_late_audio import _launch


class AudioStreamTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0), params={})
        self.torch = MagicMock()
        self.cuda = self.torch.cuda
        self.cuda.Stream.side_effect = lambda device: Mock(device=device)
        for context in (patch.dict(sys.modules, torch=self.torch), patch.dict(os.environ)):
            context.start()
            self.addCleanup(context.stop)
        os.environ.pop("H3_SP8_REUSE_AUDIO_STREAM", None)

    def run_request(self, duration, pipeline=None):
        p = pipeline or self.pipeline
        p.params["duration_seconds"] = duration
        audio = Mock()
        audio.device.type = "cpu"
        done, thread = _launch(p, lambda: audio, {})
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertIs(done.result(timeout=0)[0], audio)
        return self.cuda.stream.call_args.args[0]

    def test_reuse_keeps_per_request_fences(self):
        os.environ["H3_SP8_REUSE_AUDIO_STREAM"] = "1"
        inputs = [Mock(), Mock()]
        self.cuda.current_stream.side_effect = inputs
        lane = self.run_request(5)
        self.assertIs(self.run_request(5), lane)
        self.cuda.Stream.assert_called_once_with(device=self.pipeline.device)
        self.assertEqual(lane.wait_stream.call_args_list, [call(s) for s in inputs])
        self.assertEqual(lane.synchronize.call_count, 2)

    def test_default_opt_out_and_longer_clips(self):
        self.assertIsNot(self.run_request(5), self.run_request(5))
        os.environ["H3_SP8_REUSE_AUDIO_STREAM"] = "1"
        lane = self.run_request(5)
        for duration in (10, 15):
            self.assertIsNot(self.run_request(duration), self.run_request(duration))
        self.assertIs(self.run_request(5), lane)
        os.environ["H3_SP8_REUSE_AUDIO_STREAM"] = "0"
        self.assertIsNot(self.run_request(5), lane)

    def test_scope_is_one_pipeline_and_device(self):
        os.environ["H3_SP8_REUSE_AUDIO_STREAM"] = "1"
        lane = self.run_request(5)
        other = SimpleNamespace(device=self.pipeline.device, params={})
        self.assertIsNot(self.run_request(5, other), lane)
        self.pipeline.device = SimpleNamespace(type="cuda", index=1)
        self.assertIsNot(self.run_request(5), lane)
