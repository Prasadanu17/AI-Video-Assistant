import os
import random
import threading
import time
from collections import OrderedDict

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever,
    DEFAULT_K,
    COLLECTION_NAME,
)

# Rate-limit-aware request scheduler & response cache for Mistral API
_MISTRAL_SEMAPHORE = threading.Semaphore(2)
_PACE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0
_MIN_REQUEST_INTERVAL = float(os.getenv("MISTRAL_MIN_INTERVAL_SEC", "0.8"))

_CACHE_LOCK = threading.Lock()
_RESPONSE_CACHE: OrderedDict = OrderedDict()
_MAX_CACHE_SIZE = 128
_CACHE_TTL_SEC = 600.0
_IN_FLIGHT_EVENTS: dict = {}
_IN_FLIGHT_RESULTS: dict = {}

FALLBACK_PHRASE = "I could not find this information in the transcript."

RAG_SYSTEM_PROMPT = """You are an intelligent video transcript assistant. Your task is to answer the user's question accurately using ONLY the provided transcript context below.

Guidelines:
1. SEMANTIC MATCHING: Understand paraphrasing, synonyms, and context. The transcript may explain the concept using colloquial or conversational language (for example, "painted door test" / "fake door test", "token economy", "inference costs", or GitHub Copilot moving from executes to token usage). Connect concepts based on their meaning in the discussion rather than requiring word-for-word matches.
2. TRUTHFUL & SUPPORTED: Rely strictly on what is stated or directly implied in the transcript context. Do not invent facts, numbers, company announcements, or outside details not found in the context.
3. PARTIAL ANSWERS: If the context answers part of the question but not all of it, answer the supported part clearly and explicitly state what is not mentioned in the transcript.
4. DISTINGUISH OPINION VS FACT: If a speaker expresses an opinion, speculation, or prediction (e.g. "I think...", "cracks are starting to show", "they will find a way"), represent it as the speaker's viewpoint, not an established industry fact.
5. STRICT FALLBACK: If and ONLY IF the transcript context contains no relevant information at all to answer the question (for example, completely unrelated general knowledge topics like geography or trivia not mentioned in the video), reply with EXACTLY:
"I could not find this information in the transcript."
Do NOT use this fallback if there is relevant discussion or context that addresses the question.
6. CONCISE & DIRECT: Be direct, structured, and concise in your response.

Transcript context:
{context}"""


def get_llm():
    from langchain_mistralai import ChatMistralAI
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY is missing. "
            "Please add it to your .env file or environment variables."
        )

    model = os.getenv("MISTRAL_MODEL", "open-mistral-nemo").strip()

    return ChatMistralAI(
        model=model,
        mistral_api_key=api_key.strip(),
        temperature=0.2,
        max_retries=5,
    )


def _extract_retry_after(exc: Exception) -> float:
    """Parse Retry-After header (seconds) from httpx/Mistral error if present."""
    resp = getattr(exc, "response", None)
    if resp is None and getattr(exc, "__cause__", None) is not None:
        resp = getattr(exc.__cause__, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
        if ra:
            try:
                return max(0.0, float(ra))
            except ValueError:
                pass
    return 0.0


def invoke_with_retry(
    chain,
    inputs,
    max_retries: int = 5,
    initial_delay: float = 2.0,
    cache_key: str = None,
):
    """
    Invoke a chain with rate-limit-aware pacing, controlled concurrency,
    Retry-After header handling, exponential backoff with jitter,
    in-flight duplicate request deduplication, and bounded response caching.
    """
    # 1. Check response cache if cache_key is provided
    if cache_key:
        with _CACHE_LOCK:
            cached = _RESPONSE_CACHE.get(cache_key)
            if cached is not None:
                val, ts = cached
                if (time.monotonic() - ts) <= _CACHE_TTL_SEC:
                    _RESPONSE_CACHE.move_to_end(cache_key)
                    return val
                _RESPONSE_CACHE.pop(cache_key, None)

            # Duplicate in-flight request prevention
            if cache_key in _IN_FLIGHT_EVENTS:
                evt = _IN_FLIGHT_EVENTS[cache_key]
            else:
                evt = None
                _IN_FLIGHT_EVENTS[cache_key] = threading.Event()
        if evt is not None:
            evt.wait(timeout=60.0)
            with _CACHE_LOCK:
                if cache_key in _IN_FLIGHT_RESULTS:
                    res_or_err = _IN_FLIGHT_RESULTS[cache_key]
                    if isinstance(res_or_err, Exception):
                        raise res_or_err
                    return res_or_err

    delay = initial_delay
    global _LAST_REQUEST_TS
    try:
        for attempt in range(max_retries):
            try:
                with _MISTRAL_SEMAPHORE:
                    with _PACE_LOCK:
                        now = time.monotonic()
                        wait_s = _MIN_REQUEST_INTERVAL - (now - _LAST_REQUEST_TS)
                        if wait_s > 0:
                            time.sleep(wait_s)
                        _LAST_REQUEST_TS = time.monotonic()
                    result = chain.invoke(inputs)

                if cache_key:
                    with _CACHE_LOCK:
                        _RESPONSE_CACHE[cache_key] = (result, time.monotonic())
                        if len(_RESPONSE_CACHE) > _MAX_CACHE_SIZE:
                            _RESPONSE_CACHE.popitem(last=False)
                        _IN_FLIGHT_RESULTS[cache_key] = result
                return result
            except Exception as e:
                err_str = str(e)
                is_rate_limit = (
                    "429" in err_str
                    or "Rate limit exceeded" in err_str
                    or "rate_limited" in err_str
                    or "503" in err_str
                )
                if is_rate_limit and attempt < max_retries - 1:
                    retry_after = _extract_retry_after(e)
                    jittered = delay * random.uniform(0.75, 1.35)
                    sleep_sec = min(30.0, max(retry_after, jittered))
                    print(
                        f"[!] Mistral rate limit/transient error. Pausing for {sleep_sec:.1f}s before retry "
                        f"(attempt {attempt + 1}/{max_retries})..."
                    )
                    time.sleep(sleep_sec)
                    delay = min(30.0, delay * 2.0)
                    continue
                if cache_key:
                    with _CACHE_LOCK:
                        _IN_FLIGHT_RESULTS[cache_key] = e
                raise
    finally:
        if cache_key:
            with _CACHE_LOCK:
                ev = _IN_FLIGHT_EVENTS.pop(cache_key, None)
                if ev is not None:
                    ev.set()


def format_docs(docs: list) -> str:
    """Format retrieved documents with chunk index labels and timestamps for clear LLM grounding."""
    if not docs:
        return "No transcript context available."

    formatted = []
    for i, doc in enumerate(docs):
        chunk_idx = doc.metadata.get("chunk_index", i)
        ts_label = doc.metadata.get("timestamp_label", "")
        header = f"[Transcript Excerpt {i + 1} (Chunk #{chunk_idx}{f', {ts_label}' if ts_label else ''})]"
        formatted.append(
            f"{header}:\n{doc.page_content.strip()}"
        )
    return "\n\n".join(formatted)


def create_rag_runnable(retriever, llm=None):
    """Assemble the LCEL RAG chain from retriever and LLM."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough, RunnableLambda

    if llm is None:
        llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def build_rag_chain(
    transcript: str,
    session_id: str = None,
    k: int = DEFAULT_K,
    collection_name: str = COLLECTION_NAME,
    segments: list = None,
    verbose: bool = False,
):
    """
    Build a fresh vector store from the transcript and return an LCEL RAG chain.
    Ensures clean session isolation so transcripts from different videos/sessions
    are never cross-retrieved.
    """
    import uuid
    active_session_id = str(session_id).strip() if session_id else f"sess_{uuid.uuid4().hex[:8]}"

    vector_store = build_vector_store(
        transcript=transcript,
        session_id=active_session_id,
        collection_name=collection_name,
        segments=segments,
        clear_existing=True,
    )
    retriever = get_retriever(vector_store, session_id=active_session_id, k=k)
    llm = get_llm()

    rag_chain = create_rag_runnable(retriever, llm)
    try:
        object.__setattr__(rag_chain, "session_id", active_session_id)
        object.__setattr__(rag_chain, "retriever", retriever)
    except Exception:
        pass

    return rag_chain


def load_rag_chain(
    session_id: str,
    k: int = DEFAULT_K,
    collection_name: str = COLLECTION_NAME,
    verbose: bool = False,
):
    """Load an existing Chroma collection and return an LCEL RAG chain filtered by session_id."""
    clean_session_id = str(session_id).strip() if session_id else None
    if not clean_session_id:
        raise ValueError(
            "A valid session_id is required to load a RAG chain. "
            "Loading without a session_id is prohibited to prevent cross-video data leakage."
        )

    vector_store = load_vector_store(collection_name=collection_name)
    retriever = get_retriever(vector_store, session_id=clean_session_id, k=k, raise_on_missing=True)
    llm = get_llm()

    rag_chain = create_rag_runnable(retriever, llm)
    try:
        object.__setattr__(rag_chain, "session_id", clean_session_id)
        object.__setattr__(rag_chain, "retriever", retriever)
    except Exception:
        pass

    return rag_chain


def get_retrieved_chunks(retriever, question: str) -> list:
    """Diagnostic helper to inspect chunks retrieved for a given query."""
    return retriever.invoke(question)


def ask_question(rag_chain, question: str, retriever=None, verbose: bool = False) -> str:
    """
    Ask a question against the RAG chain with optional diagnostic logging.
    """
    print(f"\nQuestion: {question}")

    # Diagnostic logging if verbose is requested or DEBUG_RAG environment variable is set
    debug_mode = verbose or os.getenv("DEBUG_RAG", "0") in ("1", "true", "True")
    if retriever is None and hasattr(rag_chain, "retriever"):
        retriever = getattr(rag_chain, "retriever", None)

    if debug_mode and retriever is not None:
        docs = retriever.invoke(question)
        print(f"[Debug] Retrieved {len(docs)} chunk(s):")
        for i, d in enumerate(docs):
            idx = d.metadata.get("chunk_index", "?")
            preview = d.page_content.replace("\n", " ")[:120]
            print(f"  - Chunk #{idx}: {preview}...")

    sess = getattr(rag_chain, "session_id", "")
    c_key = f"rag:{sess}:{question.strip()}" if sess and isinstance(question, str) else None
    answer = invoke_with_retry(rag_chain, question, cache_key=c_key)
    print(f"\nAnswer:\n{answer}\n")
    return answer

