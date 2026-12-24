"""Streaming export module smoke tests."""
import unittest


class H3StreamingTest(unittest.TestCase):
    def test_streaming_module_imports_as_a_package(self):
        from turbodiffusion.h3.stream_ffmpeg import StreamingMP4

        self.assertEqual(StreamingMP4.__name__, "StreamingMP4")


if __name__ == "__main__":
    unittest.main()
