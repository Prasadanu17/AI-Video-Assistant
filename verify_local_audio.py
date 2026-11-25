"""
Reusable Local Audio & Video Verification Script (Priority 4).

Supports WAV, MP3, and video recordings across:
- English, Hindi, Nepali, and Mixed-Language (en+hi, en+ne, hi+ne, en+hi+ne, auto)

Usage:
    python verify_local_audio.py --input path/to/recording.wav --language auto --mode balanced
    python verify_local_audio.py --input meeting.mp4 --language nepali --reference ref.txt
"""

import argparse
import difflib
import os
import sys
import time
import wave
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.speaker_diarizer import diarize_segments
from core.meeting_intelligence import extract_hierarchical_intelligence
from core.meeting_qa import parse_timestamp_range


def get_audio_duration_seconds(path: str) -> float:
    """Determine actual audio duration in seconds for WAV or media files."""
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                return wf.getnframes() / float(wf.getframerate())
        except Exception:
            pass
    try:
        import soundfile as sf
        info = sf.info(path)
        return float(info.duration)
    except Exception:
        pass
    try:
        from pydub import AudioSegment
        return len(AudioSegment.from_file(path)) / 1000.0
    except Exception:
        return 0.0


def compute_reference_accuracy(hypothesis: str, reference: str) -> dict:
    """Compute simple token-level WER approximation and sequence similarity."""
    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()
    if not ref_words:
        return {"similarity": 0.0, "word_overlap": 0.0}
    sm = difflib.SequenceMatcher(None, ref_words, hyp_words)
    overlap = len(set(ref_words) & set(hyp_words)) / len(set(ref_words))
    return {
        "similarity": round(sm.ratio() * 100.0, 2),
        "word_overlap": round(overlap * 100.0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Verify local audio/video through the full AI Meeting Assistant pipeline.")
    parser.add_argument("--input", required=True, help="Path to local WAV, MP3, or video file.")
    parser.add_argument(
        "--language",
        default="auto",
        help="Language mode: auto, english, hindi, nepali, en+hi, en+ne, hi+ne, en+hi+ne",
    )
    parser.add_argument("--mode", default="balanced", choices=["fast", "balanced", "high_accuracy"], help="Processing mode")
    parser.add_argument("--reference", default=None, help="Optional path to reference transcript .txt or inline text")
    parser.add_argument("--no-diarization", action="store_true", help="Disable optional speaker diarization")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[!] Input file not found: {args.input}")
        sys.exit(1)

    t_total0 = time.perf_counter()
    actual_duration = get_audio_duration_seconds(args.input)

    if args.input.lower().endswith(".wav"):
        chunks = [args.input]
    else:
        chunks = process_input(args.input)
        if actual_duration <= 0 and chunks:
            actual_duration = sum(get_audio_duration_seconds(c) for c in chunks)

    print("=" * 72)
    print(f"LOCAL AUDIO VERIFICATION: {args.input}")
    print(f"Language Mode: {args.language} | Processing Mode: {args.mode} | Duration: {actual_duration:.2f}s")
    print("=" * 72)

    t0 = time.perf_counter()
    tx_res = transcribe_all(
        chunks,
        language=args.language,
        return_original=True,
        processing_mode=args.mode,
    )
    t_trans = time.perf_counter() - t0

    orig_text = tx_res.get("original_transcript", "")
    eng_text = tx_res.get("transcript", "")
    segments = tx_res.get("segments", [])
    det_lang = tx_res.get("display_language", args.language)

    if not args.no_diarization and segments and args.input.lower().endswith(".wav"):
        segments = diarize_segments(args.input, segments=segments, sample_rate=16000)

    speakers = sorted({s.get("speaker", "Unknown Speaker") for s in segments})

    t_intel0 = time.perf_counter()
    report = extract_hierarchical_intelligence(
        transcript=eng_text or orig_text,
        segments=segments,
        duration_seconds=actual_duration,
    )
    t_intel = time.perf_counter() - t_intel0
    t_total = time.perf_counter() - t_total0
    rtf = (t_trans / actual_duration) if actual_duration > 0 else 0.0

    # Timestamp validation
    invalid_ts = []
    if actual_duration > 0:
        limit = actual_duration + 2.0
        for t in report.topics_discussed:
            for ts_field in (t.start_time, t.end_time):
                if ts_field and ts_field != "Not specified":
                    s_s, _ = parse_timestamp_range(ts_field)
                    if s_s > limit:
                        invalid_ts.append(f"Topic '{t.topic_title}': {ts_field}")
        for d in report.key_decisions:
            if d.timestamp and d.timestamp != "Not specified":
                s_s, _ = parse_timestamp_range(d.timestamp)
                if s_s > limit:
                    invalid_ts.append(f"Decision '{d.decision}': {d.timestamp}")
        for a in report.action_items:
            if a.timestamp and a.timestamp != "Not specified":
                s_s, _ = parse_timestamp_range(a.timestamp)
                if s_s > limit:
                    invalid_ts.append(f"Action '{a.task}': {a.timestamp}")

    print(f"\nDetected Languages : {det_lang}")
    print(f"Actual Duration    : {actual_duration:.2f}s")
    print(f"Transcription Time : {t_trans:.2f}s (RTF: {rtf:.2f}x)")
    print(f"Intelligence Time  : {t_intel:.2f}s")
    print(f"Total E2E Time     : {t_total:.2f}s")
    print(f"Speaker Labels     : {speakers}")
    print(f"\nOriginal Transcript:\n{orig_text}")
    print(f"\nEnglish Translation:\n{eng_text}")

    if args.reference:
        ref_txt = open(args.reference, encoding="utf-8").read() if os.path.exists(args.reference) else args.reference
        acc = compute_reference_accuracy(eng_text or orig_text, ref_txt)
        print(f"\nReference Accuracy : Similarity={acc['similarity']}% | Word Overlap={acc['word_overlap']}%")

    print("\n--- Comprehensive Meeting Report ---")
    print(f"Title     : {report.title}")
    print(f"Overview  : {report.meeting_overview}")
    print(f"Summary   : {report.executive_summary}")
    print(f"Topics ({len(report.topics_discussed)}):")
    for t in report.topics_discussed:
        print(f"  - {t.topic_title} [{t.start_time} - {t.end_time}]")
    print(f"Decisions ({len(report.key_decisions)}):")
    for d in report.key_decisions:
        print(f"  - {d.decision} ({d.timestamp})")
    print(f"Actions ({len(report.action_items)}):")
    for a in report.action_items:
        print(f"  - {a.task} [Assignee: {a.assignee}, Due: {a.deadline}] ({a.timestamp})")
    print(f"Attendees : {report.minutes_of_meeting.attendees_mentioned}")
    print(f"Chair     : {report.minutes_of_meeting.chair_or_facilitator}")
    print(f"Next Mtg  : {report.next_meeting_details}")
    print(f"\nTimestamp Validation (max={actual_duration:.2f}s): {'PASS (0 invalid)' if not invalid_ts else f'FAIL: {invalid_ts}'}")


if __name__ == "__main__":
    main()
