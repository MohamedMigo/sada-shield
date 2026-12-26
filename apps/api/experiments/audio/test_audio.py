import io
import tempfile
import unittest
import wave
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from sada.modules.audio_common import decode_audio, run_cli
from sada.modules.speech_recognition.transcribe import transcribe
from .evaluate import edit_distance, words


class AudioTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wav = self.root / "tone.wav"
        t = np.arange(24000, dtype=np.float64) / 24000
        samples = (3000 * np.sin(2 * np.pi * 220 * t)).astype("<i2")
        with wave.open(str(self.wav), "wb") as writer:
            writer.setparams((2, 2, 24000, 0, "NONE", ""))
            writer.writeframes(np.column_stack((samples, samples)).tobytes())

    def test_stereo_wav_becomes_16khz_mono_float(self):
        result = decode_audio(self.wav)
        self.assertEqual(result.shape, (16000,))
        self.assertEqual(result.dtype, np.float32)
        self.assertGreater(np.abs(result).max(), 0.01)

    def test_mp3_decode(self):
        path = self.root / "tone.mp3"
        with av.open(str(self.wav)) as source, av.open(str(path), "w") as target:
            stream = target.add_stream("libmp3lame", rate=24000)
            for frame in source.decode(audio=0):
                target.mux(stream.encode(frame))
            target.mux(stream.encode(None))
        result = decode_audio(path)
        self.assertLess(abs(len(result) - 16000), 20)
        self.assertGreater(np.abs(result).max(), 0.01)

    def test_reject_missing_empty_wrong_format_and_oversized_duration(self):
        for name, content in [("absent.wav", None), ("empty.mp3", b""), ("bad.wav", b"corrupt"),
                              ("wrong.mp3", self.wav.read_bytes()), ("foreign.txt", b"test")]:
            path = self.root / name
            if content is not None:
                path.write_bytes(content)
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                decode_audio(path)
        with patch("sada.modules.audio_common.MAX_SECONDS", 0.5), self.assertRaisesRegex(ValueError, "exceeds"):
            decode_audio(self.wav)

    def test_silent_input(self):
        with wave.open(str(self.wav), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", ""))
            writer.writeframes(bytes(32000))
        with self.assertRaisesRegex(ValueError, "silence"):
            decode_audio(self.wav)

    def test_missing_model_produces_cli_error(self):
        import argparse
        output = io.StringIO()
        with redirect_stderr(output):
            code = run_cli(transcribe, argparse.Namespace(audio=self.wav, model_dir=self.root, device="cpu"))
        self.assertEqual(code, 2)
        self.assertIn("local Whisper", output.getvalue())

    def test_wer_normalization_and_edit_distance(self):
        self.assertEqual(words("مَرْحَبًا، بالعـالم!"), ["مرحبا", "بالعالم"])
        self.assertEqual(edit_distance(["ا", "ب", "ج"], ["ب", "د"]), 2)
