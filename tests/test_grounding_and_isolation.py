"""
Regression tests for:
1. Preventing synthetic transcript contamination in meeting intelligence.
2. Rejecting/clamping out-of-range timestamps across all report sections.
3. Preventing cached/previous meeting results from contaminating new reports.
4. End-to-end Streamlit 'Stop & Generate Notes' workflow handoff.
"""

import json
import os
import tempfile
import wave
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from langchain_core.messages import AIMessage

from core.meeting_intelligence import (
    ComprehensiveMeetingReport,
    extract_hierarchical_intelligence,
    verify_and_align_citation,
)
from core.meeting_qa import parse_timestamp_range
from core.live_transcriber import LiveTranscript, LiveTranscriptSegment
from core.audio_recorder import AudioRecorder
from app import process_live_intelligence_ui


def _make_wav_file(path: str, duration_s: float = 2.0, sr: int = 16000):
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    pcm = (0.3 * np.sin(2 * np.pi * 300 * t) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestGroundingAndTimestampValidation(unittest.TestCase):
    """Ensure genuine transcript grounding and strict timestamp bounds."""

    def test_01_no_synthetic_contamination_in_prompt(self):
        """Verify extract_hierarchical_intelligence sends ONLY genuine segments to the LLM."""
        segments = [
            {"start": 0.0, "end": 12.0, "speaker": "Speaker 1", "text": "We need to recover deleted photos from Android."},
            {"start": 12.0, "end": 28.0, "speaker": "Speaker 1", "text": "Open the gallery trash folder and restore the files."},
        ]
        genuine_transcript = "We need to recover deleted photos from Android. Open the gallery trash folder and restore the files."

        captured_messages = []

        def fake_invoke(messages):
            captured_messages.append(messages)
            payload = {
                "title": "Android Photo Recovery Guide",
                "meeting_overview": "Explains restoring deleted photos from Android gallery trash.",
                "executive_summary": "Use the gallery trash folder to restore deleted files.",
                "detailed_meeting_summary": "Speaker 1 explained how to open the gallery trash folder and restore deleted photos.",
                "topics_discussed": [],
                "key_decisions": [],
                "action_items": [],
                "questions_and_answers": [],
                "problems_and_solutions": [],
                "important_announcements": [],
                "pending_tasks": [],
                "next_steps": [],
                "next_meeting_details": "Not mentioned in the meeting",
                "minutes_of_meeting": {
                    "meeting_type": "Tutorial / Walkthrough",
                    "chair_or_facilitator": "Unknown",
                    "attendees_mentioned": [],
                    "formal_minutes_text": "Discussed restoring deleted photos from Android gallery trash.",
                },
            }
            return AIMessage(content=json.dumps(payload))

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = fake_invoke

        report = extract_hierarchical_intelligence(
            transcript=genuine_transcript,
            segments=segments,
            duration_seconds=30.0,
            llm=mock_llm,
        )

        self.assertEqual(report.title, "Android Photo Recovery Guide")
        self.assertEqual(len(captured_messages), 1)
        human_prompt = captured_messages[0][1].content
        self.assertIn("recover deleted photos from Android", human_prompt)
        self.assertIn("gallery trash folder", human_prompt)
        # Ensure no unrelated/synthetic placeholder content is injected
        self.assertNotIn("PostgreSQL", human_prompt)
        self.assertNotIn("Q3 Budget", human_prompt)

    def test_02_reject_out_of_range_timestamps_everywhere(self):
        """Verify out-of-range timestamps (>30s) are rejected/clamped across ALL report sections."""
        segments = [
            {"start": 0.0, "end": 14.0, "text": "First let us review the Android photo recovery steps."},
            {"start": 14.0, "end": 29.5, "text": "Check the recently deleted folder before permanent deletion."},
        ]
        hallucinated_payload = {
            "title": "Photo Recovery Session",
            "meeting_overview": "Short 30-second overview.",
            "executive_summary": "Check recently deleted folder.",
            "detailed_meeting_summary": "Reviewed photo recovery steps.",
            "topics_discussed": [
                {
                    "topic_title": "Photo Recovery",
                    "topic_description": "Checking recently deleted folder.",
                    "start_time": "04:00",
                    "end_time": "08:30",
                    "decisions": [
                        {
                            "decision": "Completely fabricated decision about cloud billing",
                            "rationale": "Made up",
                            "decision_makers": "Unknown",
                            "timestamp": "[05:15]",
                            "evidence_quote": "We will upgrade cloud billing.",
                        }
                    ],
                    "action_items": [
                        {
                            "task": "Hallucinated quarterly audit",
                            "assignee": "Unknown",
                            "deadline": "Not specified",
                            "priority": "Medium",
                            "timestamp": "[06:45]",
                            "evidence_quote": "Run quarterly audit.",
                        }
                    ],
                    "questions_and_answers": [
                        {
                            "question": "Unrelated question about servers?",
                            "asked_by": "Unknown",
                            "answer": "Not mentioned in the meeting",
                            "answered_by": "Unknown",
                            "timestamp": "[07:10]",
                        }
                    ],
                    "problems_and_solutions": [
                        {
                            "problem": "Unrelated network outage",
                            "proposed_solution": "Not mentioned in the meeting",
                            "status": "Open",
                            "timestamp": "[09:00]",
                        }
                    ],
                }
            ],
            "key_decisions": [
                {
                    "decision": "Hallucinated decision at 5 minutes",
                    "rationale": "None",
                    "decision_makers": "Unknown",
                    "timestamp": "[05:00 - 05:30]",
                    "evidence_quote": "Nonexistent quote from minute 5.",
                }
            ],
            "action_items": [
                {
                    "task": "Hallucinated task at 12 minutes",
                    "assignee": "Unknown",
                    "deadline": "Not specified",
                    "priority": "High",
                    "timestamp": "[12:00]",
                    "evidence_quote": "Nonexistent quote from minute 12.",
                }
            ],
            "questions_and_answers": [
                {
                    "question": "What about the 20-minute mark?",
                    "asked_by": "Unknown",
                    "answer": "Not mentioned in the meeting",
                    "answered_by": "Unknown",
                    "timestamp": "[20:00]",
                }
            ],
            "problems_and_solutions": [
                {
                    "problem": "Out of bounds issue",
                    "proposed_solution": "Not mentioned in the meeting",
                    "status": "Open",
                    "timestamp": "[15:30]",
                }
            ],
            "minutes_of_meeting": {
                "meeting_type": "Technical Demo",
                "chair_or_facilitator": "Unknown",
                "attendees_mentioned": [],
                "formal_minutes_text": "Discussed Android photo recovery.",
            },
        }

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=json.dumps(hallucinated_payload))

        report = extract_hierarchical_intelligence(
            transcript="First let us review the Android photo recovery steps. Check the recently deleted folder before permanent deletion.",
            segments=segments,
            duration_seconds=30.0,
            llm=mock_llm,
        )

        # Topic start/end with out-of-range times must be marked Not specified (not silently clamped)
        top = report.topics_discussed[0]
        self.assertEqual(top.start_time, "Not specified")
        self.assertEqual(top.end_time, "Not specified")

        # All unsupported out-of-range timestamps must be rejected ("Not specified")
        self.assertEqual(top.decisions[0].timestamp, "Not specified")
        self.assertEqual(top.action_items[0].timestamp, "Not specified")
        self.assertEqual(top.questions_and_answers[0].timestamp, "Not specified")
        self.assertEqual(top.problems_and_solutions[0].timestamp, "Not specified")
        self.assertEqual(report.key_decisions[0].timestamp, "Not specified")
        self.assertEqual(report.action_items[0].timestamp, "Not specified")
        self.assertEqual(report.questions_and_answers[0].timestamp, "Not specified")
        self.assertEqual(report.problems_and_solutions[0].timestamp, "Not specified")

    def test_03_out_of_range_rejected_even_without_segments(self):
        """Even if segments list is empty, max_duration must reject out-of-range timestamps."""
        ts, quote = verify_and_align_citation(
            claim_text="Deploy app",
            evidence_quote="Deploy app now",
            candidate_timestamp="[04:30]",
            segments=[],
            max_duration=30.0,
        )
        self.assertEqual(ts, "Not specified")
        self.assertEqual(quote, "")


class TestCacheAndSessionContaminationPrevention(unittest.TestCase):
    """Ensure previous meeting results/sessions cannot contaminate new meetings."""

    def test_04_sequential_meetings_no_cross_contamination(self):
        """Running two meetings back-to-back produces completely isolated reports."""
        segs_a = [{"start": 0.0, "end": 10.0, "text": "Alice will finalize the Alpha launch by Monday."}]
        segs_b = [{"start": 0.0, "end": 10.0, "text": "Bob will review the Beta budget by Thursday."}]

        def fake_invoke(messages):
            prompt_text = messages[1].content
            if "Alpha launch" in prompt_text:
                return AIMessage(content=json.dumps({
                    "title": "Meeting Alpha",
                    "meeting_overview": "Alpha launch discussion.",
                    "executive_summary": "Alice handles Alpha launch.",
                    "detailed_meeting_summary": "Alice will finalize the Alpha launch by Monday.",
                    "topics_discussed": [],
                    "key_decisions": [],
                    "action_items": [{"task": "Finalize Alpha launch", "assignee": "Alice", "deadline": "Monday", "priority": "High", "timestamp": "[00:00]", "evidence_quote": "Alice will finalize the Alpha launch by Monday."}],
                    "minutes_of_meeting": {"meeting_type": "Sync", "chair_or_facilitator": "Unknown", "attendees_mentioned": ["Alice"], "formal_minutes_text": "Alpha"},
                }))
            return AIMessage(content=json.dumps({
                "title": "Meeting Beta",
                "meeting_overview": "Beta budget discussion.",
                "executive_summary": "Bob reviews Beta budget.",
                "detailed_meeting_summary": "Bob will review the Beta budget by Thursday.",
                "topics_discussed": [],
                "key_decisions": [],
                "action_items": [{"task": "Review Beta budget", "assignee": "Bob", "deadline": "Thursday", "priority": "Medium", "timestamp": "[00:00]", "evidence_quote": "Bob will review the Beta budget by Thursday."}],
                "minutes_of_meeting": {"meeting_type": "Sync", "chair_or_facilitator": "Unknown", "attendees_mentioned": ["Bob"], "formal_minutes_text": "Beta"},
            }))

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = fake_invoke

        rep_a = extract_hierarchical_intelligence("Alice will finalize the Alpha launch by Monday.", segments=segs_a, duration_seconds=10.0, llm=mock_llm)
        rep_b = extract_hierarchical_intelligence("Bob will review the Beta budget by Thursday.", segments=segs_b, duration_seconds=10.0, llm=mock_llm)

        self.assertEqual(rep_a.title, "Meeting Alpha")
        self.assertEqual(rep_b.title, "Meeting Beta")
        self.assertNotIn("Alice", rep_b.detailed_meeting_summary)
        self.assertNotIn("Alpha", rep_b.action_items[0].task)
        self.assertEqual(rep_b.action_items[0].assignee, "Bob")

    def test_05_live_transcript_session_token_blocks_stale_segments(self):
        """Stale worker segments from a previous session_token or finalized transcript are rejected."""
        lt = LiveTranscript(session_token="sess_new")
        accepted = lt.add_segment(
            LiveTranscriptSegment(index=0, start=0.0, end=5.0, text="New meeting speech", language="en"),
            session_token="sess_new",
        )
        rejected_old = lt.add_segment(
            LiveTranscriptSegment(index=1, start=5.0, end=10.0, text="Old meeting leaked speech", language="en"),
            session_token="sess_old",
        )
        self.assertTrue(accepted)
        self.assertFalse(rejected_old)
        self.assertNotIn("Old meeting leaked speech", lt.full_text)

        lt.is_finalized = True
        rejected_late = lt.add_segment(
            LiveTranscriptSegment(index=2, start=10.0, end=15.0, text="Late speech after stop", language="en"),
            session_token="sess_new",
        )
        self.assertFalse(rejected_late)


class TestStreamlitStopAndGenerateWorkflow(unittest.TestCase):
    """Test the actual Streamlit Stop & Generate Notes workflow handoff."""

    def test_06_stop_and_generate_notes_handoff_uses_real_audio_and_genuine_transcript(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "recorded_meeting.wav")
            _make_wav_file(wav_path, duration_s=3.0)

            lt = LiveTranscript(session_token="live_1")
            lt.add_segment(
                LiveTranscriptSegment(
                    index=0,
                    start=0.0,
                    end=3.0,
                    text="हम आज प्रोजेक्ट की समीक्षा करेंगे।",
                    english_text="We will review the project today.",
                    language="hi",
                ),
                session_token="live_1",
            )
            snap = lt.get_snapshot()
            eng_text = snap.get("english_full_text", "").strip()
            orig_text = snap.get("full_text", "").strip()
            analysis_transcript = eng_text if eng_text else orig_text
            original_for_record = orig_text if (eng_text and orig_text != eng_text) else None

            mock_report = ComprehensiveMeetingReport(
                title="Project Review",
                meeting_overview="Brief project review.",
                executive_summary="Reviewed the project.",
                detailed_meeting_summary="Participants agreed to review the project today.",
                topics_discussed=[],
                key_decisions=[],
                action_items=[],
                minutes_of_meeting={
                    "meeting_type": "Review",
                    "chair_or_facilitator": "Unknown",
                    "attendees_mentioned": [],
                    "formal_minutes_text": "Reviewed the project.",
                },
            )

            with patch("app.diarize_segments", side_effect=lambda src, segments, max_speakers=6: segments) as mock_diar, \
                 patch("app.extract_hierarchical_intelligence", return_value=mock_report) as mock_intel, \
                 patch("app.build_rag_chain", return_value=MagicMock()) as mock_rag:

                result = process_live_intelligence_ui(
                    transcript=analysis_transcript,
                    segments=snap["segments"],
                    language="Hindi (Translate to English)",
                    audio_source="Live Recording (mic)",
                    duration_seconds=3.0,
                    session_id="live_test_stop_gen",
                    original_transcript=original_for_record,
                    audio_path=wav_path,
                )

                # Diarization must receive the real WAV file path, not just the label
                mock_diar.assert_called_once()
                self.assertEqual(mock_diar.call_args[0][0], wav_path)

                # Meeting intelligence must receive ONLY the genuine English transcript & 3.0s duration
                mock_intel.assert_called_once()
                self.assertEqual(mock_intel.call_args.kwargs["transcript"], "We will review the project today.")
                self.assertEqual(mock_intel.call_args.kwargs["duration_seconds"], 3.0)

                # Result preserves both English and original Devanagari transcripts
                self.assertEqual(result["transcript"], "We will review the project today.")
                self.assertEqual(result["original_transcript"], "हम आज प्रोजेक्ट की समीक्षा करेंगे।")
                self.assertEqual(result["session_id"], "live_test_stop_gen")
                mock_rag.assert_called_once()


class TestDiarizationWavFormatsAndRateLimiting(unittest.TestCase):
    """Regression tests for WAV decoding, NaN safety, speaker clustering, and Mistral rate limiting."""

    def test_07_unverified_speaker_clusters_not_promoted_to_attendees_or_chair(self):
        """Generic Speaker 1..N labels must be stripped from attendees_mentioned and chair_or_facilitator."""
        segs = [{"start": 0.0, "end": 5.0, "speaker": "Speaker 1", "text": "Let us review the slides."}]
        payload = {
            "title": "Slide Review",
            "meeting_overview": "Brief slide review.",
            "executive_summary": "Reviewed slides.",
            "detailed_meeting_summary": "Reviewed slides.",
            "topics_discussed": [],
            "key_decisions": [],
            "action_items": [],
            "minutes_of_meeting": {
                "meeting_type": "Review",
                "chair_or_facilitator": "Speaker 1",
                "attendees_mentioned": ["Speaker 1", "Speaker 2", "Unknown Speaker", "Dr. Sharma"],
                "formal_minutes_text": "Reviewed slides.",
            },
        }
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=json.dumps(payload))
        rep = extract_hierarchical_intelligence("Let us review the slides.", segments=segs, duration_seconds=5.0, llm=mock_llm)
        self.assertEqual(rep.minutes_of_meeting.chair_or_facilitator, "Unknown")
        self.assertEqual(rep.minutes_of_meeting.attendees_mentioned, ["Dr. Sharma"])

    def test_08_diarization_wav_formats_and_nan_safety(self):
        """Verify 16-bit PCM, 24-bit PCM, 32-bit int PCM, 32-bit float WAVs and NaN audio produce no warnings/crashes."""
        import struct
        import warnings
        from core.speaker_diarizer import diarize_segments, extract_acoustic_fingerprint

        # NaN/Inf audio returns None cleanly without RuntimeWarning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            bad_pcm = np.array([np.nan, np.inf, -np.inf] * 2000, dtype=np.float32)
            fp = extract_acoustic_fingerprint(bad_pcm, sample_rate=16000)
            self.assertIsNone(fp)
            runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
            self.assertEqual(len(runtime_warns), 0)

        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
        tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        segs = [{"start": 0.0, "end": 1.0, "text": "Hello"}, {"start": 1.0, "end": 2.0, "text": "World"}]

        def _write_wav(path: str, fmt: str):
            n_samples = len(tone)
            if fmt == "16bit":
                raw = (tone * 32767.0).astype("<i2").tobytes()
                audio_tag, sampwidth = 1, 2
            elif fmt == "24bit":
                ints = (tone * 8388607.0).astype("<i4")
                raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
                audio_tag, sampwidth = 1, 3
            elif fmt == "32int":
                raw = (tone * 2147483647.0).astype("<i4").tobytes()
                audio_tag, sampwidth = 1, 4
            else:  # 32float
                raw = tone.astype("<f4").tobytes()
                audio_tag, sampwidth = 3, 4

            data_size = len(raw)
            byte_rate = sr * sampwidth
            block_align = sampwidth
            header = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF", 36 + data_size, b"WAVE", b"fmt ",
                16, audio_tag, 1, sr, byte_rate, block_align, sampwidth * 8,
                b"data", data_size,
            )
            with open(path, "wb") as f:
                f.write(header + raw)

        with tempfile.TemporaryDirectory() as tmpdir:
            for fmt in ("16bit", "24bit", "32int", "32float"):
                p = os.path.join(tmpdir, f"test_{fmt}.wav")
                _write_wav(p, fmt)
                res = diarize_segments(p, segments=[dict(s) for s in segs], sample_rate=sr)
                self.assertEqual(len(res), 2)
                self.assertEqual(res[0]["speaker"], "Speaker 1")
                self.assertEqual(res[1]["speaker"], "Speaker 1")

            # Missing audio -> Unknown Speaker
            res_missing = diarize_segments(os.path.join(tmpdir, "nonexistent.wav"), segments=[dict(s) for s in segs])
            self.assertEqual(res_missing[0]["speaker"], "Unknown Speaker")

    def test_09_mistral_rate_limit_backoff_and_cache(self):
        """Verify invoke_with_retry handles 429 with Retry-After and caches repeated queries."""
        from core.rag_engine import invoke_with_retry

        class FakeResp:
            headers = {"Retry-After": "0.05"}

        class Fake429(Exception):
            response = FakeResp()

        calls = {"count": 0}

        def fake_chain_invoke(q):
            calls["count"] += 1
            if calls["count"] == 1:
                raise Fake429("Error response 429: Rate limit exceeded")
            return f"Answer for {q}"

        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = fake_chain_invoke

        ans1 = invoke_with_retry(mock_chain, "What was decided?", max_retries=3, initial_delay=0.01, cache_key="test_rl_1")
        self.assertEqual(ans1, "Answer for What was decided?")
        self.assertEqual(calls["count"], 2)

        # Second identical call hits cache without invoking chain again
        ans2 = invoke_with_retry(mock_chain, "What was decided?", max_retries=3, initial_delay=0.01, cache_key="test_rl_1")
        self.assertEqual(ans2, "Answer for What was decided?")
        self.assertEqual(calls["count"], 2)
