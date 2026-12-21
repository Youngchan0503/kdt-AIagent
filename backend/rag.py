"""실제 카드 약관 PDF 로딩, 청크 분할, Chroma 벡터 DB 저장 및 검색 모듈 (더미 없음)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache
import base64
import logging
import math
from pypdf import PdfReader
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import bs4
import httpx
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import PDF_DIR, CHROMA_DIR, OPENAI_API_KEY, OPENAI_CHAT_MODEL, OPENAI_EMBED_MODEL
from backend import evidence
from backend.rules import CATEGORY_KEYWORDS

COLLECTION_NAME = "card_terms"

_vectorstore: Optional[Chroma] = None


def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBED_MODEL, max_retries=0, timeout=5) if OPENAI_API_KEY else None
    _vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    return _vectorstore


def init_rag() -> None:
    """Ensure Chroma collection is initialized (no dummy seeding)."""
    _get_vectorstore()
    _similarity_model()


def _korean_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return 0.0
    ko_chars = len(re.findall(r"[가-힣]", non_space))
    return ko_chars / len(non_space)


def _load_with_pdftotext(file_path: Path) -> List[Document]:
    """Fallback PDF extractor using poppler's pdftotext when PyPDFLoader produces garbled Korean."""
    if not shutil.which("pdftotext"):
        return []
    try:
        proc = subprocess.run(
            ["pdftotext", str(file_path), "-"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        pages = proc.stdout.split("\x0c")
        docs: List[Document] = []
        for idx, pg in enumerate(pages):
            txt = pg.strip()
            if txt:
                docs.append(Document(page_content=txt, metadata={"page": idx, "source": str(file_path)}))
        return docs
    except Exception:
        return []


def _load_text_fallback(file_path: Path) -> List[Document]:
    """Text-only fallback loader using PyPDFLoader and poppler's pdftotext."""
    try:
        loader = PyPDFLoader(str(file_path))
        raw_docs = loader.load()
    except Exception:
        raw_docs = []

    pypdf_text = "\n".join((d.page_content or "").strip() for d in raw_docs).strip()
    if not pypdf_text or _korean_ratio(pypdf_text) < 0.05:
        fallback_docs = _load_with_pdftotext(file_path)
        fallback_text = "\n".join(d.page_content for d in fallback_docs).strip()
        if fallback_docs and _korean_ratio(fallback_text) > _korean_ratio(pypdf_text):
            raw_docs = fallback_docs

    return raw_docs


_VISION_PAGE_PROMPT = (
    "당신은 한국 신용카드 상품설명서/약관 문서 정밀 변환기입니다.\n"
    "첨부된 페이지 이미지의 모든 텍스트, 표, 각주, 예외 조건을 빠짐없이 깔끔한 Markdown으로 변환하세요.\n\n"
    "규칙:\n"
    "1. 표는 반드시 Markdown 표(| 열1 | 열2 |) 형식으로 변환하고, 병합된 셀의 행·열 관계가 깨지지 않게 정확히 풀어 쓰세요.\n"
    "2. 숫자(할인율 %, 금액, 전월실적 구간, 월 한도, 건당 최소금액, 횟수)를 절대 임의로 바꾸거나 생략하지 마세요.\n"
    "3. 이미지에 없는 내용을 지어내지 말고, 부가 설명이나 인사말 없이 변환된 Markdown 본문만 출력하세요."
)


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:markdown|md)?\s*\n?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def _parse_single_page_with_vision(llm: ChatOpenAI, img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    msg = HumanMessage(
        content=[
            {"type": "text", "text": _VISION_PAGE_PROMPT},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
            },
        ]
    )
    resp = llm.invoke([msg])
    content = resp.content
    if isinstance(content, str):
        return _strip_code_fence(content)
    if isinstance(content, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return _strip_code_fence("\n".join(parts))
    return _strip_code_fence(str(content))


def _load_with_vision_llm(file_path: Path) -> List[Document]:
    """Render each PDF page to PNG via pdftoppm and convert to clean Markdown with a Vision LLM."""
    if not OPENAI_API_KEY or not shutil.which("pdftoppm"):
        return []

    with tempfile.TemporaryDirectory(prefix="pdf_vision_") as tmp_dir:
        out_prefix = str(Path(tmp_dir) / "page")
        try:
            proc = subprocess.run(
                ["pdftoppm", "-png", "-r", "180", str(file_path), out_prefix],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                return []
        except Exception:
            return []

        image_paths = sorted(
            Path(tmp_dir).glob("page-*.png"),
            key=lambda p: int(p.stem.rsplit("-", 1)[-1]),
        )
        if not image_paths:
            return []

        llm = ChatOpenAI(
            model=OPENAI_CHAT_MODEL,
            temperature=0.0,
            timeout=60.0,
            max_retries=1,
        )

        def _worker(idx_and_path: Tuple[int, Path]) -> Tuple[int, Optional[str]]:
            idx, img_path = idx_and_path
            try:
                txt = _parse_single_page_with_vision(llm, img_path)
                return idx, txt or None
            except Exception:
                return idx, None

        max_workers = min(5, len(image_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_worker, enumerate(image_paths)))

    fallback_map: Dict[int, str] = {}
    if any(txt is None for _idx, txt in results):
        for fb_doc in _load_text_fallback(file_path):
            pg = int(fb_doc.metadata.get("page", 0))
            fallback_map[pg] = (fb_doc.page_content or "").strip()

    docs: List[Document] = []
    for idx, txt in sorted(results, key=lambda x: x[0]):
        final_txt = (txt or fallback_map.get(idx, "")).strip()
        if final_txt:
            docs.append(
                Document(
                    page_content=final_txt,
                    metadata={"page": idx, "source": str(file_path), "parser": "vision_llm" if txt else "text_fallback"},
                )
            )
    return docs


def load_pdf_documents(file_path: Path) -> Tuple[List[Document], str]:
    """
    Fast text-first PDF loader (PyPDFLoader + pdftotext fallback).
    Automatically escalates to Multimodal Vision LLM (pdftoppm + ChatOpenAI Vision)
    only when text extraction yields too little or garbled Korean text (e.g. scanned/image PDFs).
    """
    raw_docs = _load_text_fallback(file_path)
    text_joined = "\n".join((d.page_content or "").strip() for d in raw_docs).strip()
    if len(text_joined) < 100 or _korean_ratio(text_joined) < 0.05:
        vision_docs = _load_with_vision_llm(file_path)
        if vision_docs:
            raw_docs = vision_docs

    combined_parts: List[str] = []
    for d in raw_docs:
        txt = (d.page_content or "").strip()
        if txt:
            page_num = int(d.metadata.get("page", 0)) + 1
            combined_parts.append(f"[Page {page_num}]\n{txt}")

    return raw_docs, "\n\n".join(combined_parts)


def load_url_documents(url: str) -> Tuple[List[Document], str]:
    """Fetch a card product webpage URL and extract clean text as LangChain Documents."""
    try:
        resp = httpx.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
            },
            follow_redirects=True,
            timeout=15.0,
        )
        resp.raise_for_status()
    except Exception as e:
        raise ValueError(f"URL을 불러오지 못했습니다: {e}")

    soup = bs4.BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "svg"]):
        tag.decompose()

    lines: List[str] = []
    for raw_line in soup.get_text("\n").splitlines():
        line = re.sub(r"\{\{.*?\}\}", "", raw_line).strip()
        if line and len(line) >= 2:
            lines.append(line)

    full_text = "\n".join(lines).strip()
    if len(full_text) < 50:
        raise ValueError(
            "웹페이지에서 충분한 텍스트를 추출하지 못했습니다. (자바스크립트 전용 페이지일 수 있습니다)"
        )

    doc = Document(page_content=full_text, metadata={"page": 0, "source": url})
    return [doc], full_text


def ingest_documents_to_chroma(
    raw_docs: List[Document],
    pdf_id: str,
    card_id: str = "",
    card_name: str = "",
) -> int:
    """Split loaded PDF documents into chunks and store them in Chroma with metadata."""
    if not raw_docs:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    if not chunks:
        return 0

    docs_to_store: List[Document] = []
    ids: List[str] = []
    for i, ch in enumerate(chunks):
        text = (ch.page_content or "").strip()
        if not text:
            continue
        page_num = int(ch.metadata.get("page", 0)) + 1
        docs_to_store.append(
            Document(
                page_content=f"[{card_name} p.{page_num}] {text}",
                metadata={
                    "pdf_id": pdf_id,
                    "card_id": card_id,
                    "card_name": card_name,
                    "page": page_num,
                    "raw_text": text,
                },
            )
        )
        ids.append(f"{pdf_id}_chunk_{i}")

    vs = _get_vectorstore()
    if vs.embeddings is None:
        return 0
    if docs_to_store:
        vs.add_documents(docs_to_store, ids=ids)

    return len(docs_to_store)


CATEGORY_RERANK_TERMS: Dict[str, List[str]] = {
    "카페": ["커피", "카페", "스타벅스", "이디야", "폴바셋"],
    "배달": ["배달", "배달앱", "배달의민족", "요기요", "쿠팡이츠"],
    "편의점": ["편의점", "GS25", "CU", "세븐일레븐"],
    "세금": ["국세", "지방세", "세금"],
    "통신": ["이동통신", "통신", "SKT", "KT", "LG U+", "LGU+"],
    "공과금": ["공과금", "아파트", "관리비", "전기", "도시가스"],
    "교통": ["대중교통", "지하철", "버스", "택시", "교통"],
    "쇼핑": ["온라인쇼핑", "쇼핑", "쿠팡", "무신사", "네이버"],
    "마트": ["마트", "이마트", "홈플러스", "롯데마트", "대형마트"],
    "주유": ["주유", "GS칼텍스", "리터당"],
    "구독": ["스트리밍", "넷플릭스", "유튜브", "디즈니", "멜론"],
    "영화": ["영화", "CGV", "롯데시네마", "메가박스"],
}

# Generic labels for the queried industry. Other merchant names in a category
# are used for search ranking, but should not automatically be highlighted.
CATEGORY_LABELS = {
    "카페": ["커피전문점", "커피", "카페"],
    "배달": ["배달앱", "배달"],
    "편의점": ["편의점"],
    "세금": ["국세", "지방세", "세금"],
    "통신": ["이동통신", "통신요금", "통신"],
    "공과금": ["공과금", "아파트관리비", "관리비", "전기료", "전기요금", "도시가스"],
    "교통": ["대중교통", "교통"],
    "쇼핑": ["온라인쇼핑몰", "온라인쇼핑", "쇼핑", "종합몰", "패션몰"],
    "마트": ["대형마트", "마트"],
    "주유": ["주유소", "주유"],
    "구독": ["스트리밍", "구독"],
    "보험": ["보험료"],
    "학습지": ["학습지"],
    "영화": ["영화관", "영화"],
}

_RATE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*%")


def _term_pattern(terms: List[str]) -> re.Pattern:
    alternatives = []
    for term in sorted(set(filter(None, terms)), key=len, reverse=True):
        part = re.escape(term)
        if term[0].isascii() and term[0].isalnum():
            part = r"(?<![A-Za-z0-9])" + part
        if term[-1].isascii() and term[-1].isalnum():
            part += r"(?![A-Za-z0-9])"
        alternatives.append(part)
    return re.compile("|".join(alternatives) or r"(?!)", re.IGNORECASE)


def _highlight_ranges(snippet: str, merchant: str, category: str) -> List[Tuple[int, int]]:
    """Return offsets in the original excerpt for query-relevant marks."""
    merchant = merchant.strip()
    labels = CATEGORY_LABELS.get(category, [])
    normalized = re.sub(r"\s+", "", merchant).casefold()
    aliases = [kw for kw in dict(CATEGORY_KEYWORDS).get(category, [])
               if kw.casefold() in normalized and kw not in labels]
    merchant_pattern = _term_pattern([merchant, *aliases])
    label_pattern = _term_pattern(labels)
    other_labels = _term_pattern([label for cat, names in CATEGORY_LABELS.items()
                                  if cat != category for label in names])
    # Prefer lines that name the merchant; otherwise use its industry label.
    has_merchant = bool(merchant_pattern.search(snippet))
    lines = snippet.splitlines(keepends=True)
    starts = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)

    ranges = []
    for i, line in enumerate(lines):
        merchant_hits = list(merchant_pattern.finditer(line))
        label_hits = list(label_pattern.finditer(line))
        if not (merchant_hits if has_merchant else label_hits):
            continue
        ranges.extend((starts[i] + m.start(), starts[i] + m.end())
                      for m in [*merchant_hits, *label_hits])

        # A rates table may wrap a shared row after a comma. Only follow that
        # continuation when the current line contains no rate of its own.
        rate_line = i
        anchor = max(m.end() for m in (merchant_hits or label_hits))
        rates = list(_RATE.finditer(line, anchor))
        if rates:
            between = line[anchor:rates[0].start()]
            if other_labels.search(between) or re.search(r"[;。]|\.(?!\d)|제외|없음", between):
                rates = []
        if not rates and line.rstrip().endswith((",", "·")) and i + 1 < len(lines):
            rate_line = i + 1
            next_line = lines[rate_line]
            next_rates = list(_RATE.finditer(next_line))
            if (len(next_rates) >= 2 and not next_line[next_rates[-1].end():].strip()
                    and all(not next_line[a.end():b.start()].strip()
                            for a, b in zip(next_rates, next_rates[1:]))):
                rates = next_rates
        if rates:
            # Consecutive percentages are columns of the same benefit row.
            # Stop at another clause instead of marking every number nearby.
            first = rates[0]
            ranges.append((starts[rate_line] + first.start(), starts[rate_line] + first.end()))
            previous = first
            for rate in rates[1:]:
                if lines[rate_line][previous.end():rate.start()].strip():
                    break
                ranges.append((starts[rate_line] + rate.start(), starts[rate_line] + rate.end()))
                previous = rate

    # Merge overlaps, for example a merchant name that is also an industry label.
    merged = []
    for start, end in sorted(ranges):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged

BOILERPLATE_PENALTY_TERMS = [
    "휴업·파산",
    "해외 결제",
    "해외 이용 안내",
    "연체가산금리",
    "고객센터 1577",
    "문자메시지 전송서비스",
    "무이자 할부",
    "금융소비자",
    "여신금융협회",
]


def _rerank_score(text: str, merchant: str, category: str) -> int:
    score = 0
    t_upper = text.upper()
    m_clean = merchant.strip().upper()
    if m_clean and m_clean in t_upper:
        score += 8
    for kw in CATEGORY_RERANK_TERMS.get(category, []):
        if kw.upper() in t_upper:
            score += 4
    if not score:
        return 0
    if "%" in text or "할인" in text or "적립" in text:
        score += 2
    for bp in BOILERPLATE_PENALTY_TERMS:
        if bp in text and bp not in merchant:
            score -= 6
    return score


def _extract_relevant_snippet(text: str, merchant: str, category: str, max_len: int = 280) -> str:
    """Slice a chunk centered around the matched merchant/category keyword instead of always taking the first 260 chars."""
    clean = text.strip()
    if len(clean) <= max_len:
        return clean

    t_upper = clean.upper()
    hit_pos = -1
    candidates = [merchant.strip()] + CATEGORY_RERANK_TERMS.get(category, [])
    for kw in candidates:
        if not kw:
            continue
        pos = t_upper.find(kw.upper())
        if pos != -1:
            hit_pos = pos
            break

    if hit_pos == -1 or hit_pos < 60:
        return clean[: max_len - 1].rstrip() + "…"

    start = max(0, hit_pos - 60)
    # Snap start to nearest whitespace/newline for clean reading
    ws = clean.rfind("\n", max(0, start - 30), start + 1)
    if ws != -1:
        start = ws + 1
    end = min(len(clean), start + max_len)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


@lru_cache(maxsize=32)
def _page_text(filename, page, modified):
    return PdfReader(PDF_DIR / filename).pages[page - 1].extract_text()


def _normalize_page(text):
    return re.sub(r"[\s\x00-\x1f]+", " ", text).strip()


def _quote(parts, texts, page_text):
    """Gather complete clauses, falling back to the full page for split rows."""
    snippet, marks = "", []
    for pattern in parts:
        match = next((hit for text in texts if (hit := re.search(pattern, text))), None)
        if match is None:
            match = re.search(pattern, page_text())
        if not match:
            continue
        if snippet:
            snippet += " … "
        offset = len(snippet) - match.start()
        snippet += match[0]
        for start, end in match.regs[1:]:
            if start >= 0:
                marks.append((start + offset, end + offset))
    return snippet, marks


@lru_cache(maxsize=1)
def _similarity_model():
    """Use the local Korean encoder when available. Never download weights."""
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download("jhgan/ko-sbert-nli", local_files_only=True)
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(path, device="cpu", local_files_only=True)
    except Exception as exc:
        logging.getLogger(__name__).info("Using character similarity (%s)", type(exc).__name__)
        return None


def _character_terms(text):
    text = re.sub(r"[\W_]+", "", text.casefold())
    return {text[i:i+2] for i in range(len(text) - 1)}


def _score_sources(sources, merchant, category, amount):
    """Compare the payment query with each excerpt, excluding generated explanations."""
    if not sources:
        return sources
    industry = "" if category == "기타" else f" {category}"
    query = f"{merchant}에서 {amount:,}원 결제 시{industry} 카드 혜택과 실적 조건"
    excerpts = [source["snippet"] for source in sources]
    model = _similarity_model()
    scores = None
    if model is not None:
        try:
            vectors = model.encode([query, *excerpts], normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            scores = (vectors[1:] @ vectors[0]).tolist()
        except Exception:
            logging.getLogger(__name__).warning("Could not encode source excerpts", exc_info=True)
    method = "ko-sbert"
    if scores is None or not all(math.isfinite(s) for s in scores):
        method = "character"
        terms = _character_terms(query)
        scores = []
        for snippet in excerpts:
            other = _character_terms(snippet)
            norm = math.sqrt(len(terms) * len(other))
            scores.append(len(terms & other) / norm if norm else 0.0)
    for source, score in zip(sources, scores):
        source.update(similarity=max(0.0, min(1.0, score)), similarity_method=method)
    return sources


def policy_sources(clauses, merchant, category):
    """Read the winning rule first. Keep each excerpt on its own PDF page."""
    if not clauses:
        return []
    sources = []
    for clause in clauses:
        pid, filename = clause["pdf_id"], clause["filename"]
        path = PDF_DIR / filename
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            continue
        try:
            rows = _get_vectorstore().get(where={"pdf_id": pid}, include=["metadatas", "documents"])
            chunks = [(_normalize_page(meta.get("raw_text") or doc), meta.get("page"))
                      for meta, doc in zip(rows["metadatas"], rows["documents"]) if meta and doc]
        except Exception:
            chunks = []
        for page, parts in evidence.passages(clause, merchant, category):
            texts = [text for text, number in chunks if number == page]
            def full_page():
                return _normalize_page(_page_text(filename, page, modified))
            snippet, marks = _quote(parts, texts, full_page)
            if not snippet or not marks:
                continue
            sources.append(dict(pdf_id=pid, card_name=clause["card_name"], page=page,
                                snippet=snippet, highlight_ranges=marks))
            if len(sources) == 3:
                return _score_sources(sources, merchant, category, clause["amount"])
    return _score_sources(sources, merchant, category, clauses[0]["amount"])


def search_terms(
    query: str,
    ordered_pdf_ids: Optional[List[str]] = None,
    merchant: str = "",
    category: str = "",
    k: int = 3,
) -> List[dict]:
    """
    Hybrid vector search + keyword reranking over real uploaded card PDFs in Chroma.
    Prioritizes the 1st-ranked card's actual benefit clauses and demotes legal boilerplate.
    """
    vs = _get_vectorstore()
    # Reuse one query embedding across cards. The stored text also works offline.
    vector = None
    if vs.embeddings is not None:
        try:
            vector = vs.embeddings.embed_query(query)
        except Exception:
            pass

    def _to_item(d: Document) -> dict:
        meta = d.metadata or {}
        full_text = re.sub(r"[\x00-\x09\x0b-\x1f]+", " ", str(meta.get("raw_text") or d.page_content)).strip()
        snippet = _extract_relevant_snippet(full_text, merchant, category, max_len=280)
        return {
            "pdf_id": str(meta.get("pdf_id", "")),
            "card_name": str(meta.get("card_name", "카드 약관")),
            "page": int(meta.get("page", 1)),
            "snippet": snippet,
            "full_text": full_text,
        }

    raw_hits: List[dict] = []

    for idx, pid in enumerate(ordered_pdf_ids or [None]):
        where = {"pdf_id": pid} if pid else None
        keep = k
        if ordered_pdf_ids:
            keep = 2 if idx == 0 and len(ordered_pdf_ids) < 3 else 1
        docs = []
        if vector is not None:
            try:
                docs = vs.similarity_search_by_vector(vector, k=10, filter=where)
            except Exception:
                vector = None
        if not any(_rerank_score(d.page_content, merchant or query, category) > 0 for d in docs):
            rows = vs.get(where=where, include=["metadatas", "documents"])
            docs = [Document(page_content=t, metadata=m or {}) for t, m in
                    zip(rows["documents"], rows["metadatas"]) if t]
        items = [_to_item(d) for d in docs]
        scored = [(_rerank_score(it["full_text"], merchant or query, category), it) for it in items]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        positive = [it for score, it in scored[:keep] if score > 0]
        if positive:
            raw_hits.extend(positive)
        elif items and ordered_pdf_ids:
            # Generic PDF fallback: return top vector/document hit even when keyword rerank is 0
            raw_hits.extend(items[:keep])
        if len(raw_hits) >= k:
            break

    final: List[dict] = []
    seen = set()
    for r in raw_hits:
        key = (r["card_name"], r["page"], r["snippet"][:80])
        if key in seen:
            continue
        seen.add(key)
        final.append(
            {
                "pdf_id": r["pdf_id"] or None,
                "card_name": r["card_name"],
                "page": r["page"],
                "snippet": r["snippet"],
                "highlight_ranges": _highlight_ranges(r["snippet"], merchant, category),
            }
        )
    return final[:k]


def retrieve_candidate_pdfs(
    query: str,
    exclude_pdf_ids: Optional[List[str]] = None,
    top_k: int = 20,
) -> List[dict]:
    """Stage 1 (Retrieval) for 2-stage new-card recommendation over unowned catalog PDFs."""
    vs = _get_vectorstore()
    if vs is None or vs.embeddings is None:
        return []

    try:
        total_docs = vs._collection.count()
        if total_docs <= 0:
            return []
    except Exception:
        return []

    excluded = set(exclude_pdf_ids or [])
    fetch_k = min(max(top_k * 5, 40), total_docs)
    try:
        docs_with_scores = vs.similarity_search_with_score(query, k=fetch_k)
    except Exception:
        return []

    best_by_pdf: Dict[str, dict] = {}
    for d, dist in docs_with_scores:
        meta = d.metadata or {}
        pid = str(meta.get("pdf_id", ""))
        if not pid or pid in excluded:
            continue
        cos_sim = round(max(0.0, min(1.0, 1.0 - float(dist) / 2.0)), 4)
        prev = best_by_pdf.get(pid)
        if prev is None or cos_sim > prev["score"]:
            raw_text = str(meta.get("raw_text") or d.page_content).strip()
            best_by_pdf[pid] = {
                "pdf_id": pid,
                "card_name": str(meta.get("card_name", "카드 약관")),
                "page": int(meta.get("page", 1)),
                "score": cos_sim,
                "snippet": raw_text[:180].strip(),
            }

    candidates = sorted(best_by_pdf.values(), key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


def delete_pdf_from_chroma(pdf_id: str) -> None:
    vs = _get_vectorstore()
    if vs is None:
        return
    try:
        vs.delete(where={"pdf_id": pdf_id})
    except Exception:
        pass


def clear_all_chroma_docs() -> None:
    """Remove all documents from Chroma collection (used on /api/demo/reset)."""
    vs = _get_vectorstore()
    if vs is None:
        return
    try:
        existing = vs.get()
        ids = existing.get("ids", [])
        if ids:
            vs.delete(ids=ids)
    except Exception:
        pass
