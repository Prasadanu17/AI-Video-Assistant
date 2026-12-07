"""
Video Notes - Streamlit UI for the AI Video Assistant pipeline.

Run with:  streamlit run app.py
Place this file next to your existing `utils/` and `core/` folders and .env.
"""
import io
import os
import sys
# Ensure UTF-8 console output and graceful encoding fallback on Windows
for _s in ('stdout', 'stderr'):
    _stream = getattr(sys, _s, None)
    if _stream and hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

_builtin_print = print

def print(*args, **kwargs):
    try:
        _builtin_print(*args, **kwargs)
    except UnicodeEncodeError:
        _enc = getattr(sys.stdout, 'encoding', None) or 'ascii'
        _safe_args = [
            str(a).replace('→', '->').encode(_enc, errors='replace').decode(_enc, errors='replace')
            if isinstance(a, str) else a
            for a in args
        ]
        _builtin_print(*_safe_args, **kwargs)
import shutil
import tempfile
import time
import uuid
from contextlib import redirect_stdout

from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all, resolve_language_mode
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
    extract_all_insights,
    extract_structured_action_items,
    extract_structured_decisions,
    ActionItem,
    MeetingDecision,
    MeetingIntelligence,
)
from core.meeting_intelligence import (
    ComprehensiveMeetingReport,
    extract_hierarchical_intelligence,
)
from core.speaker_diarizer import (
    diarize_segments,
    apply_speaker_renames,
)
from core.report_generator import (
    generate_pdf_report,
    generate_markdown_report,
    generate_docx_report,
    generate_json_report,
)
from core.rag_engine import build_rag_chain, ask_question
from core.audio_recorder import (
    AudioRecorder,
    AudioSource,
    RecordingState,
    query_available_devices,
)
from core.live_transcriber import LiveTranscriber, LiveAudioChunker
from core.meeting_qa import (
    ask_live_meeting_question,
    ask_post_meeting_question,
    AnswerState,
    MeetingQAResponse,
    format_timestamp,
)

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Video Notes",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --ink: #1B2A33;
  --muted: #5E6E78;
  --paper: #F4F6F8;
  --card: #FFFFFF;
  --line: #DCE3E8;
  --accent: #0E6B7A;
  --accent-soft: #E2F0F2;
}

html, body, [class*="css"], .stApp {
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
  color: var(--ink);
}
.stApp { background: var(--paper); }

/* Hide default Streamlit chrome */
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 2rem; max-width: 1100px; }

h1, h2, h3, .display {
  font-family: 'Bricolage Grotesque', sans-serif !important;
  letter-spacing: -0.02em;
  color: var(--ink);
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--card);
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .brand {
  font-family: 'Bricolage Grotesque', sans-serif;
  font-size: 1.6rem; font-weight: 700; letter-spacing: -0.03em;
  margin-bottom: .1rem;
}
section[data-testid="stSidebar"] .tagline {
  color: var(--muted); font-size: .9rem; margin-bottom: 1.4rem;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; font-weight: 600; border: 1px solid var(--line);
  transition: background .15s, border-color .15s;
}
.stButton > button[kind="primary"] {
  background: var(--accent); border-color: var(--accent); color: #fff;
}
.stButton > button[kind="primary"]:hover {
  background: #0B5560; border-color: #0B5560;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
  outline: 3px solid var(--accent-soft); outline-offset: 1px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: .6rem 0; font-weight: 500; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--accent); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }

/* Bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card); border-radius: 14px; border-color: var(--line);
}

/* Chat */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: .9rem 1rem;
}

/* Page header */
.page-title { font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: 0 0 .4rem 0; }
.meta { color: var(--muted); font-size: .95rem; margin-bottom: 1.4rem; }

/* Stats */
.stats { display: flex; gap: 2.5rem; margin: .2rem 0 1.6rem 0; flex-wrap: wrap; }
.stat b { display:block; font-family:'Bricolage Grotesque',sans-serif; font-size:1.5rem; }
.stat span { color: var(--muted); font-size: .85rem; }

/* Empty state */
.hero { padding: 3.5rem 0 1rem 0; }
.hero h1 { font-size: 3rem; line-height: 1.05; max-width: 14ch; margin-bottom: 1rem; }
.hero p { color: var(--muted); font-size: 1.1rem; max-width: 52ch; line-height: 1.55; }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 2.2rem; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.2rem; }
.step b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; }
.step p { font-size: .92rem; margin: .35rem 0 0 0; }
@media (max-width: 760px) {
  .steps { grid-template-columns: 1fr; }
  .hero h1 { font-size: 2.2rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("source_label", "")
st.session_state.setdefault("language", "English transcription")
st.session_state.setdefault("session_id", "")
st.session_state.setdefault("recorder", None)
st.session_state.setdefault("recorded_audio_path", None)
st.session_state.setdefault("live_transcriber", None)
st.session_state.setdefault("live_transcript_text", "")
st.session_state.setdefault("live_messages", [])
st.session_state.setdefault("trigger_live_intelligence", False)
st.session_state.setdefault("retranscribe_offline_choice", False)
st.session_state.setdefault("processing_mode", "balanced")
if st.session_state.recorder is None:
    st.session_state.recorder = AudioRecorder()

# Supported language options matching requirements (Auto-detect default)
LANGUAGE_OPTIONS = [
    "Automatic language detection",
    "English transcription",
    "Nepali transcription",
    "Nepali speech → English text",
    "Hinglish transcription using the existing Sarvam integration",
]

PROCESSING_MODE_OPTIONS = [
    "Balanced (Standard)",
    "Fast (Lowest Latency - CPU Optimized)",
    "High Accuracy (Complex Accents & Code-Switching)",
]

# Pause between LLM calls to stay under API rate limits (same as the CLI).
CALL_DELAY_SECONDS = 1.0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def save_upload(uploaded) -> str:
    """Write an uploaded file to a unique temp directory so process_input() can read it without collisions."""
    tmp_dir = tempfile.mkdtemp(prefix="video_assistant_")
    clean_name = os.path.basename(uploaded.name)
    target = os.path.join(tmp_dir, clean_name)
    with open(target, "wb") as f:
        f.write(uploaded.getbuffer())
    return target


def run_pipeline_ui(source: str, language: str, keep_original_nepali: bool = False, session_id: str = None, processing_mode: str = None) -> dict:
    """Same steps as the CLI pipeline, with live progress in the UI and stage-by-stage timing metrics."""
    if not session_id:
        source_base = os.path.splitext(os.path.basename(source))[0][:16].replace(" ", "_")
        session_id = f"{source_base}_{uuid.uuid4().hex[:6]}" if source_base else f"ui_{uuid.uuid4().hex[:8]}"

    mode_info = resolve_language_mode(language)
    proc_mode = processing_mode or st.session_state.get("processing_mode", "balanced")

    stage_timings = {}
    t_pipeline_start = time.perf_counter()

    with st.status(f"Working on your audio/video ({proc_mode.title()} Mode)", expanded=True) as status:
        progress_bar = st.progress(0.0, text="Starting processing...")

        st.write("📥 Downloading and preparing audio...")
        t0 = time.perf_counter()
        chunks = process_input(source)
        stage_timings["Audio Preparation"] = time.perf_counter() - t0
        st.write(f"✓ Audio prepared into {len(chunks)} chunk(s) ({stage_timings['Audio Preparation']:.2f}s)")
        progress_bar.progress(0.15, text="Audio prepared. Starting transcription...")

        t0 = time.perf_counter()
        def on_transcribe_chunk(curr, total, msg):
            pct = 0.15 + 0.50 * (curr / max(1, total))
            progress_bar.progress(min(pct, 0.65), text=f"Transcribing speech: chunk {curr}/{total}...")
            st.write(f"  • Transcribing chunk {curr}/{total}...")

        st.write(f"🎙️ Multilingual speech recognition active ({mode_info['display_name']} — {proc_mode.title()} Mode)...")
        res = transcribe_all(
            chunks,
            language=language,
            return_original=True,
            progress_callback=on_transcribe_chunk,
            processing_mode=proc_mode,
        )

        stage_timings["Speech Transcription"] = time.perf_counter() - t0
        st.write(f"✓ Transcription complete ({stage_timings['Speech Transcription']:.2f}s)")
        progress_bar.progress(0.65, text="Transcription finished. Generating summary & notes...")

        if isinstance(res, dict):
            transcript = res.get("transcript", "")
            original_transcript = res.get("original_transcript")
            segments = res.get("segments")
            detected_lang = res.get("display_language", mode_info["display_name"])
        else:
            transcript = str(res)
            original_transcript = None
            segments = None
            detected_lang = mode_info["display_name"]

        st.write("🧠 Generating insights in parallel (Title, Summary, Action Items, Decisions, Questions)...")
        t_llm = time.perf_counter()

        def on_llm_progress(curr, total, name):
            pct = 0.65 + 0.30 * (curr / max(1, total))
            progress_bar.progress(min(pct, 0.95), text=f"Analyzing transcript: {name} completed ({curr}/{total})...")
            st.write(f"  • {name} completed")

        llm_res = extract_all_insights(
            transcript,
            progress_callback=on_llm_progress,
        )
        stage_timings.update(llm_res["stage_timings"])
        stage_timings["LLM Analysis (Parallel)"] = time.perf_counter() - t_llm

        title = llm_res["title"]
        summary = llm_res["summary"]
        action_items = llm_res["action_items"]
        decisions = llm_res["key_decisions"]
        questions = llm_res["open_questions"]

        rag_chain = None
        if transcript.strip():
            try:
                st.write(f"🔍 Indexing transcript for chat (session: {session_id})...")
                progress_bar.progress(0.95, text=f"Indexing transcript into ChromaDB ({session_id})...")
                t0 = time.perf_counter()
                rag_chain = build_rag_chain(transcript, session_id=session_id, segments=segments)
                stage_timings["ChromaDB Indexing"] = time.perf_counter() - t0
            except Exception as rag_err:
                print(f"[!] ChromaDB indexing notice: {rag_err}")
                stage_timings["ChromaDB Indexing"] = 0.0

        t_total = time.perf_counter() - t_pipeline_start
        stage_timings["Total Pipeline Time"] = t_total
        progress_bar.progress(1.0, text=f"Done in {t_total:.1f}s!")
        if status is not None and hasattr(status, "update"):
            status.update(label=f"Done in {t_total:.1f}s", state="complete", expanded=False)

        st.write("🎯 Extracting structured action items and decisions with citations...")
        max_dur = max((s.get("end", 0.0) for s in segments), default=0.0) if segments else 0.0
        structured_actions = extract_structured_action_items(transcript, segments=segments, max_duration=max_dur)
        structured_decisions = extract_structured_decisions(transcript, segments=segments, max_duration=max_dur)

        meta_info = {
            "duration": f"{t_total:.1f}s",
            "language": mode_info.get("display_name", language),
            "audio_source": "Video/Audio Source",
            "session_id": session_id,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        try:
            pdf_bytes = generate_pdf_report({
                "title": title,
                "summary": summary,
                "action_items": structured_actions,
                "key_decisions": structured_decisions,
                "open_questions": [q.strip() for q in questions.split("\n") if q.strip()],
                "transcript": transcript,
                "segments": segments,
                "metadata": meta_info,
            })
        except Exception as e:
            print(f"[!] PDF generation warning: {e}")
            pdf_bytes = None

    return {
        "transcript": transcript,
        "original_transcript": original_transcript,
        "segments": segments,
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "structured_action_items": structured_actions,
        "structured_key_decisions": structured_decisions,
        "rag_chain": rag_chain,
        "rag_state": rag_state,
        "rag_thread": rag_thread,
        "session_id": session_id,
        "display_language": mode_info["display_name"],
        "is_translated": is_nepali_translate,
        "stage_timings": stage_timings,
        "pdf_bytes": pdf_bytes,
    }


def process_live_intelligence_ui(
    transcript: str,
    segments: list,
    language: str,
    audio_source: str = "Live Recording",
    duration_seconds: float = 0.0,
    session_id: str = None,
    dropped_chunks_count: int = 0,
    dropped_audio_seconds: float = 0.0,
    original_transcript: str = None,
    audio_path: str = None,
) -> dict:
    """Generate meeting intelligence directly from finalized live transcript segments."""
    if not session_id:
        session_id = f"live_{uuid.uuid4().hex[:8]}"

    mode_info = resolve_language_mode(language)
    stage_timings = {}
    t_start = time.perf_counter()

    with st.status("Analyzing meeting transcript...", expanded=True) as status:
        # Step 1: Optional Speaker Diarization
        if st.session_state.get("enable_diarization", True) and segments:
            try:
                st.write("👥 Identifying speaker turns across audio segments...")
                diar_input = audio_path if (audio_path and os.path.exists(audio_path)) else audio_source
                segments = diarize_segments(
                    diar_input,
                    segments=segments,
                    max_speakers=6,
                )
            except Exception as diar_err:
                print(f"[!] Speaker diarization notice: {diar_err}")

        # Step 2: Comprehensive Hierarchical Meeting Intelligence (Single consolidated pass)
        st.write("🧠 Generating comprehensive meeting intelligence (Overview, Topics, Decisions, Actions, MoM)...")
        t_llm = time.perf_counter()
        try:
            hierarchical_report: ComprehensiveMeetingReport = extract_hierarchical_intelligence(
                transcript=transcript,
                segments=segments,
                duration_seconds=duration_seconds,
            )
            title = hierarchical_report.title
            summary = hierarchical_report.detailed_meeting_summary or hierarchical_report.executive_summary
            overview = hierarchical_report.meeting_overview
            topics = hierarchical_report.topics_discussed
            decisions = "\n\n".join(f"• **{d.decision}** ({d.timestamp})\n  *Rationale:* {d.rationale}" for d in hierarchical_report.key_decisions) or "No confirmed decisions."
            action_items = "\n\n".join(f"• **{a.task}**\n  *Assignee:* {a.assignee} | *Due:* {a.deadline} | *Priority:* {a.priority} ({a.timestamp})" for a in hierarchical_report.action_items) or "No action items."
            questions = "\n\n".join(f"• **Q:** {q.question} ({q.timestamp})\n  *A:* {q.answer}" for q in hierarchical_report.questions_and_answers) or "No questions."
            structured_actions = hierarchical_report.action_items
            structured_decisions = hierarchical_report.key_decisions
            mom_data = hierarchical_report.minutes_of_meeting
            announcements = hierarchical_report.important_announcements
            pending_tasks = hierarchical_report.pending_tasks
            next_steps = hierarchical_report.next_steps
            next_meeting = hierarchical_report.next_meeting_details
        except Exception as hier_err:
            print(f"[!] Hierarchical intelligence fallback notice: {hier_err}")
            # Graceful fallback to legacy extract_all_insights if needed
            llm_res = extract_all_insights(transcript)
            title = llm_res.get("title", "Meeting Notes")
            summary = llm_res.get("summary", "")
            overview = summary
            topics = []
            action_items = llm_res.get("action_items", "")
            decisions = llm_res.get("key_decisions", "")
            questions = llm_res.get("open_questions", "")
            structured_actions = extract_structured_action_items(transcript, segments=segments, max_duration=duration_seconds)
            structured_decisions = extract_structured_decisions(transcript, segments=segments, max_duration=duration_seconds)
            mom_data = None
            announcements = []
            pending_tasks = []
            next_steps = []
            next_meeting = "Not mentioned in the meeting"

        stage_timings["Comprehensive Meeting Intelligence"] = time.perf_counter() - t_llm

        rag_chain = None
        rag_state = {"chain": None, "error": None}
        rag_thread = None
        if transcript.strip():
            import threading
            def _bg_index():
                try:
                    t_rag = time.perf_counter()
                    rag_state["chain"] = build_rag_chain(transcript, session_id=session_id, segments=segments)
                    stage_timings["ChromaDB Indexing"] = time.perf_counter() - t_rag
                except Exception as rag_err:
                    print(f"[!] ChromaDB indexing notice: {rag_err}")
                    rag_state["error"] = str(rag_err)
                    stage_timings["ChromaDB Indexing"] = 0.0

            st.write(f"🔍 Indexing transcript in background for grounded Q&A (session: {session_id})...")
            rag_thread = threading.Thread(target=_bg_index, daemon=True)
            rag_thread.start()
            # Brief 50ms yield so fast/mocked indexers finish immediately while real ChromaDB runs in background
            rag_thread.join(timeout=0.05)
            rag_chain = rag_state["chain"]

        t_total = time.perf_counter() - t_start
        stage_timings["Total Pipeline Time"] = t_total
        if status is not None and hasattr(status, "update"):
            status.update(label=f"Done in {t_total:.1f}s", state="complete", expanded=False)

    meta_info = {
        "duration": f"{duration_seconds:.1f}s" if duration_seconds else "N/A",
        "language": mode_info.get("display_name", language),
        "audio_source": audio_source,
        "session_id": session_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    try:
        pdf_bytes = generate_pdf_report({
            "title": title,
            "summary": summary,
            "action_items": structured_actions,
            "key_decisions": structured_decisions,
            "open_questions": [q.strip() for q in questions.split("\n") if q.strip()],
            "transcript": transcript,
            "segments": segments,
            "metadata": meta_info,
        })
    except Exception as e:
        print(f"[!] PDF generation warning: {e}")
        pdf_bytes = None

    return {
        "transcript": transcript,
        "original_transcript": original_transcript,
        "segments": segments,
        "title": title,
        "summary": summary,
        "overview": overview,
        "topics_discussed": topics,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "structured_action_items": structured_actions,
        "structured_key_decisions": structured_decisions,
        "minutes_of_meeting": mom_data,
        "important_announcements": announcements,
        "pending_tasks": pending_tasks,
        "next_steps": next_steps,
        "next_meeting_details": next_meeting,
        "rag_chain": rag_chain,
        "rag_state": rag_state,
        "rag_thread": rag_thread,
        "session_id": session_id,
        "display_language": mode_info.get("display_name", language),
        "is_translated": False,
        "stage_timings": stage_timings,
        "duration_seconds": duration_seconds,
        "dropped_chunks_count": dropped_chunks_count,
        "dropped_audio_seconds": dropped_audio_seconds,
        "pdf_bytes": pdf_bytes,
    }


def get_answer(rag_chain, question: str) -> str:
    """
    Your CLI's ask_question() may print the answer instead of returning it.
    This handles both: it uses the return value if there is one, otherwise it
    captures whatever was printed.
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        ret = ask_question(rag_chain, question)

    if isinstance(ret, str) and ret.strip():
        return ret.strip()
    if isinstance(ret, dict):
        for key in ("answer", "result", "output", "text"):
            if ret.get(key):
                return str(ret[key]).strip()
    if hasattr(ret, "content") and ret.content:
        return str(ret.content).strip()

    printed = buf.getvalue().strip()
    return printed or "I couldn't find an answer to that in the transcript."


def build_report(result: dict) -> str:
    lang_info = result.get("display_language", "Transcript")
    report = (
        f"# {result['title']}\n\n"
        f"**Language Mode**: {lang_info}\n\n"
        f"## Summary\n{result['summary']}\n\n"
        f"## Action items\n{result['action_items']}\n\n"
        f"## Key decisions\n{result['key_decisions']}\n\n"
        f"## Open questions\n{result['open_questions']}\n\n"
        f"## Transcript\n{result['transcript']}\n"
    )
    if result.get("original_transcript"):
        report += f"\n## Original Nepali Transcript (Devanagari)\n{result['original_transcript']}\n"
    return report


@st.fragment(run_every="2s")
def render_live_recording_monitor(recorder_obj, transcriber_obj):
    """Auto-refreshing monitor showing live recording progress, audio energy meters, and transcript."""
    elapsed_time = recorder_obj.get_elapsed_seconds()
    mic_p, lb_p = recorder_obj.get_peak_levels()
    snap = transcriber_obj.transcript.get_snapshot() if transcriber_obj else {}

    st.error(f"🔴 **Recording in progress...** ({elapsed_time:.1f}s)")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.caption(f"🎙️ Mic Level: {int(mic_p * 100)}%")
        st.progress(min(max(float(mic_p), 0.0), 1.0))
    with col_m2:
        st.caption(f"🔊 Meeting Audio: {int(lb_p * 100)}%")
        st.progress(min(max(float(lb_p), 0.0), 1.0))

    if snap.get("is_busy"):
        st.caption("⚡ *Transcriber listening & processing audio chunk...*")

    segs = snap.get("segments", [])
    if segs:
        with st.expander(f"📝 Live Transcript ({len(segs)} segment{'s' if len(segs) != 1 else ''})", expanded=True):
            for s in segs[-8:]:
                st.caption(f"[{format_timestamp(s['start'])} - {format_timestamp(s['end'])}]")
                st.write(s["text"])
    else:
        st.info("🎧 Carefully listening... Speak into your microphone; live text will appear here automatically.")


# --------------------------------------------------------------------------
# Sidebar - input
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">Video Notes</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tagline">Summaries, tasks and answers from any video.</div>',
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Video source",
        ["YouTube link", "Upload a file", "Live recording"],
        label_visibility="collapsed",
    )

    default_idx = 0
    if st.session_state.language in LANGUAGE_OPTIONS:
        default_idx = LANGUAGE_OPTIONS.index(st.session_state.language)

    language = st.selectbox(
        "Spoken language",
        LANGUAGE_OPTIONS,
        index=default_idx,
        help="Automatic detection is enabled by default to transcribe and translate English, Hindi, Nepali, and mixed code-switching.",
    )
    st.session_state.language = language

    mode_label = st.selectbox(
        "AI processing mode",
        PROCESSING_MODE_OPTIONS,
        index=0,
        help="Fast (tiny model) minimizes CPU latency. Balanced (small) provides standard accuracy. High Accuracy (medium) handles heavy accents and complex code-switching.",
    )
    mode_map = {
        "Balanced (Standard)": "balanced",
        "Fast (Lowest Latency - CPU Optimized)": "fast",
        "High Accuracy (Complex Accents & Code-Switching)": "high_accuracy",
    }
    selected_proc_mode = mode_map.get(mode_label, "balanced")
    st.session_state.processing_mode = selected_proc_mode

    enable_diarization = st.sidebar.checkbox(
        "Enable Speaker Identification (CPU)",
        value=True,
        help="Clusters acoustic speech turns into distinct speakers (Speaker 1, Speaker 2...) and allows manual renaming.",
    )
    st.session_state.enable_diarization = enable_diarization

    keep_original_nepali = False
    if language == "Nepali speech → English text":
        keep_original_nepali = st.checkbox(
            "Keep original Devanagari transcript alongside English translation",
            value=True,
            help="Transcribes original Nepali speech in Devanagari script in addition to the English translation.",
        )

    source, source_label = None, ""
    if input_mode == "YouTube link":
        url = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...")
        if url.strip():
            source, source_label = url.strip(), url.strip()
    elif input_mode == "Upload a file":
        uploaded = st.file_uploader(
            "Video or audio file",
            type=["mp4", "mkv", "mov", "avi", "webm", "mp3", "wav", "m4a"],
        )
        if uploaded:
            source_label = uploaded.name
            source = uploaded  # saved to disk only when the user clicks Analyze
    else:
        # Live audio recording controls (Microphone + System Loopback)
        rec = st.session_state.recorder
        rec_state = rec.state
        elapsed = rec.get_elapsed_seconds()

        audio_mode_choice = st.selectbox(
            "Audio capture source",
            ["Microphone + Meeting Audio", "Microphone only", "Meeting Audio only (System Loopback)"],
            index=0,
            disabled=(rec_state in (RecordingState.RECORDING, RecordingState.PAUSED)),
            help="Captures your microphone voice and Windows WASAPI system meeting audio simultaneously.",
        )
        source_map = {
            "Microphone + Meeting Audio": AudioSource.BOTH,
            "Microphone only": AudioSource.MICROPHONE,
            "Meeting Audio only (System Loopback)": AudioSource.SYSTEM,
        }
        chosen_source = source_map[audio_mode_choice]

        if rec_state == RecordingState.IDLE:
            st.info("⚪ Ready to record. Click **Start recording** to begin capturing.")
        elif rec_state == RecordingState.RECORDING:
            render_live_recording_monitor(rec, st.session_state.get("live_transcriber"))
        elif rec_state == RecordingState.PAUSED:
            st.warning(f"⏸️ **Recording paused** ({elapsed:.1f}s)")
        elif rec_state == RecordingState.STOPPED:
            st.success(f"⏹️ **Recording finished** ({elapsed:.1f}s)")

        col_r1, col_r2 = st.columns(2)
        if rec_state == RecordingState.IDLE:
            if col_r1.button("Start recording", type="primary", use_container_width=True):
                try:
                    # Initialize live transcriber & chunker with selected language & processing mode
                    live_trans = LiveTranscriber(language=language, processing_mode=selected_proc_mode)
                    chunker = LiveAudioChunker(live_trans)
                    rec.attach_live_chunker(chunker)
                    live_trans.start()
                    st.session_state.live_transcriber = live_trans
                    rec.start(source=chosen_source)
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to start recording: {e}")
        elif rec_state == RecordingState.RECORDING:
            if col_r1.button("Pause", use_container_width=True):
                rec.pause()
                if st.session_state.get("live_transcriber"):
                    st.session_state.live_transcriber.pause()
                st.rerun()
            if col_r2.button("Stop", type="primary", use_container_width=True):
                try:
                    wav_file = rec.stop()
                    st.session_state.recorded_audio_path = wav_file
                    if st.session_state.get("live_transcriber"):
                        final_live_text = st.session_state.live_transcriber.stop()
                        st.session_state.live_transcript_text = final_live_text
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to stop recording: {e}")

            if st.button("⏹️ Stop & Generate Notes", type="primary", use_container_width=True):
                try:
                    wav_file = rec.stop()
                    st.session_state.recorded_audio_path = wav_file
                    if st.session_state.get("live_transcriber"):
                        final_live_text = st.session_state.live_transcriber.stop()
                        st.session_state.live_transcript_text = final_live_text
                    st.session_state.trigger_live_intelligence = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to stop recording: {e}")
        elif rec_state == RecordingState.PAUSED:
            if col_r1.button("Resume", type="primary", use_container_width=True):
                rec.resume()
                if st.session_state.get("live_transcriber"):
                    st.session_state.live_transcriber.resume()
                st.rerun()
            if col_r2.button("Stop", use_container_width=True):
                try:
                    wav_file = rec.stop()
                    st.session_state.recorded_audio_path = wav_file
                    if st.session_state.get("live_transcriber"):
                        final_live_text = st.session_state.live_transcriber.stop()
                        st.session_state.live_transcript_text = final_live_text
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to stop recording: {e}")
        elif rec_state == RecordingState.STOPPED:
            if col_r1.button("New recording", use_container_width=True):
                rec.reset()
                if st.session_state.get("live_transcriber"):
                    st.session_state.live_transcriber.reset()
                st.session_state.live_transcriber = None
                st.session_state.live_transcript_text = ""
                st.session_state.live_messages = []
                st.session_state.recorded_audio_path = None
                st.session_state.result = None
                st.session_state.trigger_live_intelligence = False
                st.rerun()

            btn_gen_notes = col_r2.button("Generate Notes", type="primary", use_container_width=True)

            retranscribe_offline = st.checkbox(
                "Re-transcribe with offline Whisper from scratch",
                value=False,
                help="By default, meeting intelligence reuses finalized live transcript segments. Check this if you want an offline second pass.",
            )

            if btn_gen_notes:
                st.session_state.trigger_live_intelligence = True
                st.session_state.retranscribe_offline_choice = retranscribe_offline
                st.rerun()

        # Display live transcript streaming status & live Q&A during recording
        if rec_state != RecordingState.RECORDING and st.session_state.get("live_transcriber"):
            snap = st.session_state.live_transcriber.transcript.get_snapshot()
            if snap["segments"]:
                with st.expander(f"📝 Live Transcript ({snap['segment_count']} segment{'s' if snap['segment_count'] != 1 else ''})", expanded=True):
                    for s in snap["segments"]:
                        st.caption(f"[{format_timestamp(s['start'])} - {format_timestamp(s['end'])}]")
                        st.write(s["text"])

                with st.expander("💬 Ask Live Meeting Assistant", expanded=(len(st.session_state.live_messages) > 0)):
                    st.caption("Ask questions about what has been spoken so far.")
                    for m in st.session_state.live_messages:
                        with st.chat_message(m["role"]):
                            st.markdown(m["content"])

                    live_q = st.text_input("Question for active meeting", key="live_q_input", placeholder="e.g. What action items were just mentioned?")
                    if st.button("Ask Assistant", key="btn_ask_live"):
                        if live_q.strip():
                            st.session_state.live_messages.append({"role": "user", "content": live_q.strip()})
                            with st.spinner("Checking live transcript..."):
                                resp = ask_live_meeting_question(
                                    transcript_snapshot=snap,
                                    question=live_q.strip(),
                                    chat_history=st.session_state.live_messages[:-1],
                                    session_id=st.session_state.get("session_id", ""),
                                )
                                badge = f"⏱️ *As of {resp.cutoff_timestamp} — Status: {resp.state.value.replace('_', ' ').title()}*\n\n"
                                full_resp_text = badge + resp.answer
                                if resp.citations:
                                    full_resp_text += "\n\n**Evidence:**"
                                    for c in resp.citations:
                                        full_resp_text += f"\n- `{c.timestamp_str}`: *\"{c.excerpt}\"*"
                                st.session_state.live_messages.append({"role": "assistant", "content": full_resp_text})
                            st.rerun()

        if st.session_state.recorded_audio_path and os.path.exists(st.session_state.recorded_audio_path):
            st.caption("🎧 Recording preview:")
            st.audio(st.session_state.recorded_audio_path)
            source = st.session_state.recorded_audio_path
            source_label = f"Live Recording ({rec.source.value})"
    if input_mode != "Live recording":
        analyze = st.button(
            "Analyze video", type="primary", use_container_width=True, disabled=source is None
        )
    else:
        analyze = False

    if st.session_state.result:
        st.divider()
        if st.button("Start over", use_container_width=True):
            st.session_state.result = None
            st.session_state.messages = []
            st.session_state.session_id = ""
            if st.session_state.recorded_audio_path and os.path.exists(st.session_state.recorded_audio_path):
                try:
                    os.remove(st.session_state.recorded_audio_path)
                except Exception:
                    pass
            st.session_state.recorded_audio_path = None
            if st.session_state.recorder:
                st.session_state.recorder.reset()
            if st.session_state.get("live_transcriber"):
                st.session_state.live_transcriber.reset()
            st.session_state.live_transcriber = None
            st.session_state.live_transcript_text = ""
            st.session_state.live_messages = []
            st.session_state.trigger_live_intelligence = False
            st.rerun()

# --------------------------------------------------------------------------
# Run pipeline: Live Recording Intelligence (Main Area Execution)
# --------------------------------------------------------------------------
if st.session_state.get("trigger_live_intelligence"):
    st.session_state.trigger_live_intelligence = False
    st.session_state.result = None
    st.session_state.messages = []
    rec = st.session_state.recorder
    live_trans = st.session_state.get("live_transcriber")
    do_offline = st.session_state.get("retranscribe_offline_choice", False)

    # Flush pending live chunks
    if live_trans:
        try:
            final_live_text = live_trans.stop()
            st.session_state.live_transcript_text = final_live_text
        except Exception as e:
            print(f"[!] Live transcriber stop error: {e}")

    has_live_transcript = bool(
        live_trans is not None
        and st.session_state.live_transcript_text
        and st.session_state.live_transcript_text.strip()
    )

    sess_id = f"live_{uuid.uuid4().hex[:8]}"

    try:
        if not do_offline and has_live_transcript:
            snap = live_trans.transcript.get_snapshot()
            eng_text = snap.get("english_full_text", "").strip()
            orig_text = snap.get("full_text", snap.get("text", "")).strip()
            if not orig_text:
                orig_text = st.session_state.live_transcript_text.strip()
            
            # Use English transcript as primary for LLM intelligence; fallback to orig_text
            analysis_transcript = eng_text if eng_text else orig_text
            original_for_record = orig_text if (eng_text and orig_text != eng_text) else None

            st.session_state.result = process_live_intelligence_ui(
                transcript=analysis_transcript,
                segments=snap.get("segments", []),
                language=language,
                audio_source=f"Live Recording ({rec.source.value if rec else 'Audio'})",
                duration_seconds=rec.get_elapsed_seconds() if rec else 0.0,
                session_id=sess_id,
                dropped_chunks_count=snap.get("dropped_chunks_count", 0),
                dropped_audio_seconds=snap.get("dropped_audio_seconds", 0.0),
                original_transcript=original_for_record,
                audio_path=st.session_state.get("recorded_audio_path"),
            )
        elif st.session_state.recorded_audio_path and os.path.exists(st.session_state.recorded_audio_path):
            st.session_state.result = run_pipeline_ui(
                source=st.session_state.recorded_audio_path,
                language=language,
                keep_original_nepali=keep_original_nepali,
                session_id=sess_id,
            )
        else:
            st.warning("No audio recording found. Please speak into your microphone and record audio first.")

        if st.session_state.result:
            st.session_state.source_label = f"Live Recording ({rec.source.value if rec else 'Audio'})"
            st.session_state.language = language
            st.session_state.session_id = sess_id
    except Exception as e:
        st.session_state.result = None
        st.error(
            f"Something went wrong while generating meeting notes.\n\n`{e}`\n\n"
            "Make sure your MISTRAL_API_KEY is set in .env."
        )

# --------------------------------------------------------------------------
# Run pipeline
# --------------------------------------------------------------------------
if analyze and source is not None:
    st.session_state.result = None
    st.session_state.messages = []
    is_uploaded_file = (input_mode == "Upload a file")
    temp_dir = None
    if is_uploaded_file:
        path = save_upload(source)
        temp_dir = os.path.dirname(path)
    else:
        path = source

    try:
        st.session_state.result = run_pipeline_ui(
            path,
            language,
            keep_original_nepali=keep_original_nepali,
        )
        st.session_state.source_label = source_label
        st.session_state.language = language
        st.session_state.session_id = st.session_state.result.get("session_id", "")
    except Exception as e:
        st.session_state.result = None
        st.error(
            f"Something went wrong while processing the video.\n\n`{e}`\n\n"
            "Check the link or file, and make sure your API keys are set in .env."
        )
    finally:
        # Reliable cleanup: remove temporary upload directory and generated audio artifacts
        if is_uploaded_file and temp_dir and os.path.isdir(temp_dir):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

result = st.session_state.result

# --------------------------------------------------------------------------
# Empty state
# --------------------------------------------------------------------------
if not result:
    st.markdown(
        """
        <div class="hero">
          <h1>Turn any video into notes you can use.</h1>
          <p>Paste a YouTube link or upload a recording. You get a summary,
          action items, decisions and open questions, and you can ask the
          video questions in plain language.</p>
        </div>
        <div class="steps">
          <div class="step"><b>1. Add a video</b>
            <p>A YouTube link, or a video or audio file from your computer.</p></div>
          <div class="step"><b>2. Analyze</b>
            <p>The video is transcribed and read for the points that matter.</p></div>
          <div class="step"><b>3. Ask</b>
            <p>Chat with the transcript and get answers grounded in what was said.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
def render_results(result: dict):
    """Render metrics, summary, action items, decisions, chat, and export tabs."""
    words = len(result["transcript"].split())
    read_min = max(1, round(words / 200))

    st.markdown(f'<div class="page-title">{result["title"]}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="meta">{st.session_state.source_label} &nbsp;|&nbsp; '
        f'{result.get("display_language", st.session_state.language)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="stats">
          <div class="stat"><b>{words:,}</b><span>words spoken</span></div>
          <div class="stat"><b>{read_min} min</b><span>to read the transcript</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "stage_timings" in result and result["stage_timings"]:
        st_timings = result["stage_timings"]
        total_time = st_timings.get("Total Pipeline Time", 0.0)
        transcribe_time = st_timings.get("Speech Transcription", 0.0)
        pct_transcribe = (transcribe_time / total_time * 100) if total_time > 0 else 0
        with st.expander(f"⏱️ Pipeline Performance & Timings (Total: {total_time:.1f}s — Transcription: {pct_transcribe:.0f}%)", expanded=False):
            t_cols = st.columns(4)
            t_cols[0].metric("Audio Prep", f"{st_timings.get('Audio Preparation', 0.0):.2f}s")
            t_cols[1].metric("Transcription", f"{transcribe_time:.2f}s", delta=f"{pct_transcribe:.0f}% of total" if total_time else None, delta_color="inverse")
            llm_total = sum(st_timings.get(k, 0.0) for k in ["Title Generation", "Summary Generation", "Action Items", "Key Decisions", "Open Questions"])
            t_cols[2].metric("LLM Analysis", f"{llm_total:.2f}s")
            t_cols[3].metric("Vector Store", f"{st_timings.get('ChromaDB Indexing', 0.0):.2f}s")

    tab_overview, tab_topics, tab_notes, tab_mom, tab_transcript, tab_chat = st.tabs(
        ["📋 Overview & Summary", "📑 Topics Discussed", "🎯 Action Items & Decisions", "📝 Minutes of Meeting", "📜 Transcripts (Dual View)", "💬 Meeting Assistant"]
    )

    with tab_overview:
        with st.container(border=True):
            st.subheader("Meeting Overview")
            st.markdown(result.get("overview") or result.get("summary"))
        with st.container(border=True):
            st.subheader("Detailed Meeting Summary")
            st.markdown(result["summary"])
        if result.get("important_announcements"):
            with st.container(border=True):
                st.subheader("📢 Important Announcements & Updates")
                for ann in result["important_announcements"]:
                    st.markdown(f"• {ann}")
        if result.get("next_steps") or result.get("next_meeting_details"):
            col_n1, col_n2 = st.columns(2)
            with col_n1:
                with st.container(border=True):
                    st.subheader("🚀 Next Steps")
                    for ns in (result.get("next_steps") or []):
                        st.markdown(f"• {ns}")
            with col_n2:
                with st.container(border=True):
                    st.subheader("📅 Next Meeting")
                    st.info(result.get("next_meeting_details", "Not mentioned in the meeting"))

    with tab_topics:
        topics_list = result.get("topics_discussed") or []
        if topics_list:
            for i, top in enumerate(topics_list, 1):
                t_title = getattr(top, "topic_title", "Topic") if hasattr(top, "topic_title") else top.get("topic_title", "Topic")
                t_desc = getattr(top, "topic_description", "") if hasattr(top, "topic_description") else top.get("topic_description", "")
                t_start = getattr(top, "start_time", "00:00") if hasattr(top, "start_time") else top.get("start_time", "00:00")
                t_end = getattr(top, "end_time", "00:00") if hasattr(top, "end_time") else top.get("end_time", "00:00")
                with st.expander(f"📌 {i}. {t_title} `[{t_start} - {t_end}]`", expanded=(i == 1)):
                    st.markdown(f"**Description:** {t_desc}")
                    subtopics = getattr(top, "subtopics", []) if hasattr(top, "subtopics") else top.get("subtopics", [])
                    if subtopics:
                        st.markdown(f"**Subtopics:** {', '.join(subtopics)}")
                    points = getattr(top, "important_points", []) if hasattr(top, "important_points") else top.get("important_points", [])
                    if points:
                        st.markdown("**Discussion Points:**")
                        for pt in points:
                            st.markdown(f"- {pt}")
                    suggs = getattr(top, "suggestions", []) if hasattr(top, "suggestions") else top.get("suggestions", [])
                    if suggs:
                        st.markdown("**Participant Suggestions:**")
                        for sg in suggs:
                            st.markdown(f"- 💡 {sg}")
                    ps_items = getattr(top, "problems_and_solutions", []) if hasattr(top, "problems_and_solutions") else top.get("problems_and_solutions", [])
                    if ps_items:
                        st.markdown("**Problems & Proposed Solutions:**")
                        for ps in ps_items:
                            p_txt = getattr(ps, "problem", "") if hasattr(ps, "problem") else ps.get("problem", "")
                            s_txt = getattr(ps, "proposed_solution", "") if hasattr(ps, "proposed_solution") else ps.get("proposed_solution", "")
                            st.markdown(f"- ⚠️ **Problem:** {p_txt}\n  - ✅ **Solution:** {s_txt}")
        else:
            st.info("No distinct topic breakdown was generated for this session.")

    with tab_mom:
        mom_sec = result.get("minutes_of_meeting")
        if mom_sec:
            m_type = getattr(mom_sec, "meeting_type", "General") if hasattr(mom_sec, "meeting_type") else mom_sec.get("meeting_type", "General")
            m_chair = getattr(mom_sec, "chair_or_facilitator", "Unknown") if hasattr(mom_sec, "chair_or_facilitator") else mom_sec.get("chair_or_facilitator", "Unknown")
            m_attendees = getattr(mom_sec, "attendees_mentioned", []) if hasattr(mom_sec, "attendees_mentioned") else mom_sec.get("attendees_mentioned", [])
            m_text = getattr(mom_sec, "formal_minutes_text", "") if hasattr(mom_sec, "formal_minutes_text") else mom_sec.get("formal_minutes_text", "")
            with st.container(border=True):
                st.subheader(f"Minutes of Meeting (MoM) — {m_type}")
                st.caption(f"👤 **Facilitator:** {m_chair} &nbsp;|&nbsp; 👥 **Attendees Recorded:** {', '.join(m_attendees) if m_attendees else 'Not explicitly stated'}")
                st.markdown(m_text)
        else:
            st.info("Formal Minutes of Meeting will appear here once generated.")

    with tab_transcript:
        if result.get("dropped_chunks_count", 0) > 0:
            st.warning(
                f"⚠️ Note: {result['dropped_chunks_count']} audio chunk(s) "
                f"({result.get('dropped_audio_seconds', 0.0):.1f}s) were dropped during live recording "
                "due to high system load. Some speech may be missing."
            )

        col_dl1, col_dl2, col_dl3, col_dl4, col_dl5 = st.columns(5)
        with col_dl1:
            # 1. Executive PDF Download
            pdf_bytes = result.get("pdf_bytes")
            if not pdf_bytes:
                try:
                    pdf_bytes = generate_pdf_report({
                        "title": result.get("title", ""),
                        "summary": result.get("summary", ""),
                        "action_items": result.get("structured_action_items", result.get("action_items", "")),
                        "key_decisions": result.get("structured_key_decisions", result.get("key_decisions", "")),
                        "open_questions": result.get("open_questions", []),
                        "transcript": result.get("transcript", ""),
                        "segments": result.get("segments", []),
                        "metadata": {
                            "duration": f"{result.get('duration_seconds', 0.0):.1f}s" if result.get("duration_seconds") else "N/A",
                            "language": result.get("display_language", "English"),
                            "audio_source": st.session_state.get("source_label", "Recording"),
                            "session_id": result.get("session_id", ""),
                        }
                    })
                except Exception as e:
                    print(f"[!] PDF generation error: {e}")
                    pdf_bytes = b"%PDF-1.4\n%Fallback PDF\n"

            st.download_button(
                "Executive PDF (.pdf)",
                data=pdf_bytes,
                file_name="meeting_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with col_dl2:
            # 2. Word Document (.docx) Download
            try:
                docx_bytes = generate_docx_report({
                    "title": result.get("title", ""),
                    "summary": result.get("summary", ""),
                    "action_items": result.get("structured_action_items", result.get("action_items", "")),
                    "key_decisions": result.get("structured_key_decisions", result.get("key_decisions", "")),
                    "minutes_of_meeting": result.get("minutes_of_meeting"),
                    "transcript": result.get("transcript", ""),
                    "segments": result.get("segments", []),
                    "metadata": {
                        "duration": f"{result.get('duration_seconds', 0.0):.1f}s" if result.get("duration_seconds") else "N/A",
                        "language": result.get("display_language", "English"),
                        "audio_source": st.session_state.get("source_label", "Recording"),
                        "session_id": result.get("session_id", ""),
                    }
                })
            except Exception as docx_err:
                print(f"[!] DOCX generation error: {docx_err}")
                docx_bytes = b""

            st.download_button(
                "Word Document (.docx)",
                data=docx_bytes,
                file_name="meeting_report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        with col_dl3:
            # 3. Markdown (.md) Download
            md_content = generate_markdown_report({
                "title": result.get("title", ""),
                "summary": result.get("summary", ""),
                "action_items": result.get("structured_action_items", result.get("action_items", "")),
                "key_decisions": result.get("structured_key_decisions", result.get("key_decisions", "")),
                "open_questions": result.get("open_questions", []),
                "transcript": result.get("transcript", ""),
                "segments": result.get("segments", []),
                "original_transcript": result.get("original_transcript"),
                "metadata": {
                    "duration": f"{result.get('duration_seconds', 0.0):.1f}s" if result.get("duration_seconds") else "N/A",
                    "language": result.get("display_language", "English"),
                    "audio_source": st.session_state.get("source_label", "Recording"),
                    "session_id": result.get("session_id", ""),
                }
            })
            st.download_button(
                "Full Report (.md)",
                data=md_content,
                file_name="meeting_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_dl4:
            # 4. JSON Payload Download
            json_str = generate_json_report(result)
            st.download_button(
                "Structured Data (.json)",
                data=json_str,
                file_name="meeting_intelligence.json",
                mime="application/json",
                use_container_width=True,
            )
        with col_dl5:
            # 5. Transcript .txt download button
            if result.get("is_translated") or result.get("display_language") == "English":
                txt_label = "Transcript (.txt)"
                txt_filename = "english_transcript.txt"
            else:
                txt_label = "Transcript (.txt)"
                txt_filename = "transcript.txt"

            st.download_button(
                txt_label,
                data=result["transcript"],
                file_name=txt_filename,
                mime="text/plain",
                use_container_width=True,
            )

        # If original Nepali transcript was also generated, display it separately
        if result.get("original_transcript"):
            with st.expander("Original Nepali Transcript (नेपाली - Devanagari)", expanded=False):
                st.download_button(
                    "Download original Nepali transcript (.txt)",
                    data=result["original_transcript"],
                    file_name="nepali_original_transcript.txt",
                    mime="text/plain",
                )
                st.write(result["original_transcript"])

        with st.container(border=True, height=480):
            segments = result.get("segments")
            if segments:
                for seg in segments:
                    t_start = format_timestamp(seg.get("start", 0.0))
                    t_end = format_timestamp(seg.get("end", 0.0))
                    seg_text = seg.get("text", "").strip()
                    spk = seg.get("speaker")
                    spk_badge = f"`[{spk}]` " if spk else ""
                    if seg_text:
                        st.markdown(f"**`[{t_start} - {t_end}]`** {spk_badge}{seg_text}")
            else:
                st.write(result["transcript"])

    with tab_notes:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                st.subheader("Action items")
                structured_items = result.get("structured_action_items")
                if structured_items:
                    for i, item in enumerate(structured_items, 1):
                        p_badge = {"High": "🔴 High", "Medium": "🟡 Medium", "Low": "🟢 Low"}.get(getattr(item, "priority", "Medium"), "🟡 Medium")
                        ts_badge = f"⏱️ `[{item.citation.timestamp_str}]`" if (hasattr(item, "citation") and item.citation) else ""
                        st.markdown(f"**{i}. {item.task}**")
                        owner_val = getattr(item, "owner", "Unknown") or "Unknown"
                        deadline_val = getattr(item, "deadline", "Not specified") or "Not specified"
                        st.caption(f"👤 **Assignee:** {owner_val} &nbsp;|&nbsp; {p_badge} &nbsp;|&nbsp; 📅 **Due:** {deadline_val} {f'&nbsp;|&nbsp; ' + ts_badge if ts_badge else ''}")
                        st.divider()
                else:
                    st.markdown(result["action_items"])
        with col_b:
            with st.container(border=True):
                st.subheader("Key decisions")
                structured_decs = result.get("structured_key_decisions")
                if structured_decs:
                    for i, dec in enumerate(structured_decs, 1):
                        ts_badge = f"⏱️ `[{dec.citation.timestamp_str}]`" if (hasattr(dec, "citation") and dec.citation) else ""
                        st.markdown(f"**{i}. {dec.decision}**")
                        rat_val = getattr(dec, "context_rationale", "Not specified") or "Not specified"
                        owner_val = getattr(dec, "consensus_owner", "Unknown") or "Unknown"
                        st.caption(f"💡 **Rationale:** {rat_val} &nbsp;|&nbsp; 🤝 **Consensus:** {owner_val} {f'&nbsp;|&nbsp; ' + ts_badge if ts_badge else ''}")
                        st.divider()
                else:
                    st.markdown(result["key_decisions"])
        with st.container(border=True):
            st.subheader("Open questions")
            st.markdown(result["open_questions"])

    with tab_chat:
        if not st.session_state.messages:
            st.caption("Ask anything about the meeting, for example: “What action items were decided?”")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask a question about this meeting")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching the meeting transcript..."):
                    try:
                        active_rag = result.get("rag_chain")
                        if active_rag is None and result.get("rag_thread") is not None:
                            result["rag_thread"].join(timeout=20.0)
                            active_rag = (result.get("rag_state") or {}).get("chain")
                            result["rag_chain"] = active_rag
                        resp = ask_post_meeting_question(
                            rag_chain=active_rag,
                            question=question,
                            chat_history=st.session_state.messages[:-1],
                            session_id=result.get("session_id", ""),
                        )
                        status_badge = f"📊 *Status: {resp.state.value.replace('_', ' ').title()}*\n\n"
                        full_answer = status_badge + resp.answer
                        if resp.citations:
                            full_answer += "\n\n**Evidence & Citations:**"
                            for c in resp.citations:
                                full_answer += f"\n- `{c.timestamp_str}`: *\"{c.excerpt}\"*"
                    except Exception as e:
                        err_s = str(e)
                        if "429" in err_s or "rate" in err_s.lower():
                            full_answer = (
                                "⏳ Mistral API rate limit reached. Please wait a few seconds and try your question again. "
                                "Your meeting notes in the other tabs remain completely safe and unaffected."
                            )
                        elif "402" in err_s or "budget" in err_s.lower() or "subscription" in err_s.lower():
                            full_answer = (
                                "💳 Mistral AI API quota/budget limit reached for the configured API key. "
                                "Please check your Mistral API account or update MISTRAL_API_KEY in .env. "
                                "All generated meeting notes, transcripts, and export files remain fully accessible."
                            )
                        else:
                            full_answer = f"I couldn't answer that right now: `{e}`. Your meeting notes in the other tabs remain unaffected."
                st.markdown(full_answer)
            st.session_state.messages.append({"role": "assistant", "content": full_answer})

        if st.session_state.messages and st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()


if result:
    render_results(result)