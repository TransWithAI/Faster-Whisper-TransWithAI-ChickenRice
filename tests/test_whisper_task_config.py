import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.modules.setdefault("pyjson5", types.SimpleNamespace(decode_io=json.load))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import faster_whisper_transwithai_chickenrice.infer as infer_module
from faster_whisper_transwithai_chickenrice.infer import (
    AudioChunk,
    Inference,
    Segment,
    SpeechSpan,
    clips_by_chunk,
    create_contiguous_chunks,
    enforce_segment_timeline,
    vad_segments_to_clip_timestamps,
)


def make_args(config_path: Path, task: str | None = None) -> Namespace:
    return Namespace(
        generation_config=str(config_path),
        task=task,
        vad_threshold=None,
        vad_min_speech_duration_ms=None,
        vad_min_silence_duration_ms=None,
        vad_speech_pad_ms=None,
        merge_segments=None,
        merge_max_gap_ms=None,
        merge_max_duration_ms=None,
        smart_split_with_vad=None,
        target_chunk_duration_s=None,
    )


class WhisperTaskConfigTests(unittest.TestCase):
    def load_config(self, config_text: str, task: str | None = None):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "generation_config.json5"
            config_path.write_text(config_text, encoding="utf-8")

            inference = Inference.__new__(Inference)
            config, _segment_merge_options, _smart_split_options = inference._load_generation_config(
                make_args(config_path, task=task)
            )
            return config

    def test_uses_task_from_generation_config(self) -> None:
        config = self.load_config('{"task": "transcribe"}')

        self.assertEqual(config["task"], "transcribe")

    def test_cli_task_overrides_generation_config(self) -> None:
        config = self.load_config('{"task": "transcribe"}', task="translate")

        self.assertEqual(config["task"], "translate")

    def test_cli_task_takes_precedence_over_invalid_config_task(self) -> None:
        config = self.load_config('{"task": "caption"}', task="transcribe")

        self.assertEqual(config["task"], "transcribe")

    def test_invalid_config_task_fails_without_cli_override(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid Whisper task"):
            self.load_config('{"task": "caption"}')

    def test_defaults_to_translate_without_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "missing.json5"
            inference = Inference.__new__(Inference)
            config, _segment_merge_options, _smart_split_options = inference._load_generation_config(
                make_args(config_path)
            )

        self.assertEqual(config["task"], "translate")


class VadClipTimestampTests(unittest.TestCase):
    def test_converts_sample_indices_to_clip_timestamp_pairs(self) -> None:
        clips = vad_segments_to_clip_timestamps([{"start": 16_000, "end": 32_000}])

        self.assertEqual(clips, [1.0, 2.0])

    def test_converts_sample_indices_to_batched_clip_dicts(self) -> None:
        clips = vad_segments_to_clip_timestamps([{"start": 16_000, "end": 32_000}], batched=True)

        self.assertEqual(clips, [{"start": 1.0, "end": 2.0}])

    def test_prepare_transcription_uses_vad_clips_when_smart_split_disabled(self) -> None:
        inference = Inference.__new__(Inference)
        inference.generation_config = {
            "language": "ja",
            "task": "translate",
            "vad_filter": True,
            "vad_parameters": {"threshold": 0.5},
        }
        inference.smart_split_options = infer_module.SmartSplitOptions(enabled=False)
        inference.vad_manager = mock.Mock()
        inference.vad_manager.get_speech_timestamps.return_value = [{"start": 16_000, "end": 32_000}]

        with mock.patch.object(infer_module, "decode_audio", return_value=[0] * 32_000):
            audio, config, duration_after_vad = inference._prepare_transcription("audio.mp3", batched=False)

        self.assertEqual(len(audio), 32_000)
        self.assertEqual(duration_after_vad, 1.0)
        self.assertFalse(config["vad_filter"])
        self.assertEqual(config["clip_timestamps"], [1.0, 2.0])
        self.assertEqual(config["beam_size"], 1)
        self.assertFalse(config["condition_on_previous_text"])


class SmartSplitTests(unittest.TestCase):
    def test_create_contiguous_chunks_prefers_silence_near_target_end(self) -> None:
        chunks = create_contiguous_chunks(
            [
                SpeechSpan(0.0, 8.0),
                SpeechSpan(12.0, 20.0),
                SpeechSpan(26.0, 35.0),
            ],
            max_duration=30.0,
            total_duration=40.0,
        )

        self.assertEqual(chunks[0], AudioChunk(0, 0.0, 23.0))
        self.assertEqual(chunks[1], AudioChunk(1, 23.0, 40.0))

    def test_clips_by_chunk_clips_spans_to_their_chunk(self) -> None:
        spans = [SpeechSpan(0.0, 8.0), SpeechSpan(12.0, 20.0), SpeechSpan(26.0, 35.0)]
        chunks = [AudioChunk(0, 0.0, 23.0), AudioChunk(1, 23.0, 40.0)]

        clips = clips_by_chunk(spans, chunks)

        self.assertEqual(clips[0], [{"start": 0.0, "end": 8.0}, {"start": 12.0, "end": 20.0}])
        # The span crossing the split point is trimmed into the second chunk.
        self.assertEqual(clips[1], [{"start": 3.0, "end": 12.0}])

    def test_chunk_clip_timestamps_rejects_clip_ending_on_chunk_end(self) -> None:
        chunk = AudioChunk(0, 0.0, 23.0)

        self.assertIsNone(Inference._chunk_clip_timestamps(chunk, {0: [{"start": 12.0, "end": 23.0}]}))
        self.assertIsNone(Inference._chunk_clip_timestamps(chunk, {}))
        self.assertEqual(
            Inference._chunk_clip_timestamps(chunk, {0: [{"start": 12.0, "end": 20.0}]}),
            [12.0, 20.0],
        )
        self.assertEqual(
            Inference._chunk_clip_timestamps(
                chunk,
                {0: [{"start": 1.5, "end": 4.0}, {"start": 9.25, "end": 12.5}]},
            ),
            [1.5, 4.0, 9.25, 12.5],
        )

    def test_smart_chunk_clips_match_faster_whisper_clip_contract(self) -> None:
        """WhisperModel.transcribe only accepts flat start/end pairs.

        faster-whisper's ``generate_segments`` turns ``clip_timestamps`` into seek
        points with ``round(ts * self.frames_per_second)``, so a dict entry raises
        ``TypeError: unsupported operand type(s) for *: 'dict' and 'int'`` and the
        whole run aborts. The batched pipeline is the only API that takes dicts.
        """
        inference = Inference.__new__(Inference)
        inference.generation_config = {"vad_filter": True}
        inference.smart_split_options = infer_module.SmartSplitOptions(enabled=True, target_chunk_duration_s=4.0)
        inference.vad_manager = mock.Mock()
        inference.vad_manager.get_speech_timestamps.return_value = [
            {"start": 0, "end": 16_000},
            {"start": 32_000, "end": 48_000},
            {"start": 80_000, "end": 96_000},
        ]

        frames_per_second = 100.0
        clips_seen: list[list[float]] = []
        seek_points: list[list[int]] = []

        class StrictModel:
            def transcribe(self, audio, **config):
                clips = config.get("clip_timestamps")
                if clips is not None:
                    # Exactly what faster-whisper does with clip_timestamps; a dict
                    # entry raises TypeError here, as it did in the reported crash.
                    seek_points.append([round(ts * frames_per_second) for ts in clips])
                    clips_seen.append(list(clips))
                return [mock.Mock(start=0.0, end=0.25, text="x")], mock.Mock(duration=1.0, duration_after_vad=0.25)

        with mock.patch.object(infer_module, "decode_audio", return_value=[0.0] * 96_000):
            inference._transcribe_smart_chunks(StrictModel(), mock.Mock(audio_path="audio.mp3"))

        self.assertTrue(clips_seen, "expected at least one chunk to use pre-computed clips")
        self.assertEqual(len(seek_points), len(clips_seen))
        for clips in clips_seen:
            self.assertEqual(len(clips) % 2, 0, "clips must stay paired start/end")
            for timestamp in clips:
                self.assertIsInstance(timestamp, float)

    def test_enforce_segment_timeline_caps_and_removes_overlaps(self) -> None:
        segments = [
            Segment(start=1_000, end=30_000, text="first"),
            Segment(start=2_000, end=4_000, text="overlap"),
            Segment(start=5_000, end=5_000, text="empty"),
        ]

        normalized = enforce_segment_timeline(segments, max_duration_ms=20_000)

        self.assertEqual(normalized, [Segment(start=1_000, end=21_000, text="first")])

    def test_smart_chunk_transcription_uses_precomputed_clips(self) -> None:
        inference = Inference.__new__(Inference)
        inference.generation_config = {
            "language": "ja",
            "task": "translate",
            "vad_filter": True,
            "vad_parameters": {"threshold": 0.5},
        }
        inference.smart_split_options = infer_module.SmartSplitOptions(enabled=True, target_chunk_duration_s=2.0)
        inference.vad_manager = mock.Mock()
        inference.vad_manager.get_speech_timestamps.return_value = [
            {"start": 0, "end": 16_000},
            {"start": 48_000, "end": 64_000},
        ]

        class FakeModel:
            def __init__(self) -> None:
                self.calls = []

            def transcribe(self, audio, **config):
                self.calls.append((len(audio), dict(config)))
                index = len(self.calls)
                segment = mock.Mock(start=0.0, end=0.5, text=f"chunk {index}")
                return [segment], mock.Mock(duration=len(audio) / 16_000, duration_after_vad=0.5)

        model = FakeModel()
        task = mock.Mock(audio_path="audio.mp3")

        with mock.patch.object(infer_module, "decode_audio", return_value=[0.0] * 80_000):
            segments, info = inference._transcribe_smart_chunks(model, task)

        self.assertEqual(len(model.calls), 3)
        # The trailing chunk's speech stops 1s before the split point, so its
        # pre-computed clips replace the internal VAD.
        self.assertFalse(model.calls[0][1]["vad_filter"])
        self.assertEqual(model.calls[0][1]["clip_timestamps"], [0.0, 1.0])
        # Chunks whose speech reaches the split point fall back to the internal
        # VAD because a clip ending exactly on the chunk end is never reached.
        self.assertTrue(model.calls[1][1]["vad_filter"])
        self.assertNotIn("clip_timestamps", model.calls[1][1])
        self.assertTrue(model.calls[2][1]["vad_filter"])
        self.assertEqual(segments[0], Segment(start=0, end=500, text="chunk 1"))
        self.assertEqual(segments[1], Segment(start=2_000, end=2_500, text="chunk 2"))
        self.assertEqual(segments[2], Segment(start=4_000, end=4_500, text="chunk 3"))
        self.assertEqual(info.duration, 5.0)
        # 1.0s of explicit clips in chunk 1 plus 0.5s reported by each chunk that
        # ran the internal VAD; whisper reports the whole chunk once clips are
        # passed, so the clip path measures its own voiced duration.
        self.assertEqual(info.duration_after_vad, 2.0)

    def test_smart_chunk_offsets_survive_internal_vad_remapping(self) -> None:
        """Segments from a chunk must land at chunk.start + in-chunk speech offset.

        faster-whisper's internal VAD squeezes out the in-chunk silence when it
        returns timestamps, so applying the chunk offset on top of the returned
        values drifts the whole subtitle timeline. Both configurations must agree.
        """
        vad_segments = [
            {"start": 0, "end": 48_000},
            {"start": 52_000, "end": 92_000},
        ]

        def collect(vad_filter: bool):
            inference = Inference.__new__(Inference)
            inference.generation_config = {
                "language": "ja",
                "task": "translate",
                "vad_filter": vad_filter,
                "vad_parameters": {"threshold": 0.5},
            }
            inference.smart_split_options = infer_module.SmartSplitOptions(enabled=True, target_chunk_duration_s=3.0)
            inference.vad_manager = mock.Mock()
            inference.vad_manager.get_speech_timestamps.return_value = list(vad_segments)

            class FakeModel:
                def __init__(self) -> None:
                    self.calls = []

                def transcribe(self, audio, **config):
                    self.calls.append(dict(config))
                    in_chunk = len(audio) / 16_000
                    # Both paths emit voiced audio only and rebase it to 0, so the
                    # returned span is the voiced length whichever path produced it.
                    speech_end = min(in_chunk, 2.5)
                    return [mock.Mock(start=0.0, end=speech_end, text="x")], mock.Mock(
                        duration=in_chunk, duration_after_vad=speech_end
                    )

            model = FakeModel()
            with mock.patch.object(infer_module, "decode_audio", return_value=[0.0] * 96_000):
                segments, _info = inference._transcribe_smart_chunks(model, mock.Mock(audio_path="audio.mp3"))
            return segments, model.calls

        segments, calls = collect(vad_filter=True)

        self.assertEqual(len(segments), 2)
        # Chunk 2 starts at 3.0s, so its clip must be expressed in chunk-relative time.
        second_clip = calls[1]["clip_timestamps"]
        # The second chunk's speech starts 0.25s after the split point, so the
        # first clip starts 0.25s after the chunk start.
        self.assertAlmostEqual(second_clip[0], 0.25, places=3)
        self.assertAlmostEqual(second_clip[1], 2.75, places=3)
        # Chunk 2 starts at 3.0s and its speech ends 2.5s later.
        self.assertEqual(segments[1].start, 3_000)
        self.assertEqual(segments[1].end, 5_500)


if __name__ == "__main__":
    unittest.main()
