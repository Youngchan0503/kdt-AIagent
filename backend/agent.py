"""Local PDF-backed wallet tools and structured reports."""
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from backend import benefits, db, rag, rules
from backend.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL, REPORT_MONTH
from backend.schemas import (
    AgentCardAdjustment, AgentEvaluationResult, AgentTraceItem, AlternativeCard, BmRecommendedCard,
    CardDiagnostic, DashboardResponse, LLMExtractedCardProfile, LLMSourceSummaries, StrategyChoice,
    MissedCase, MonthlyReportResponse, NotifyResponse, ParsedAlert, RagSourceItem, RecommendResponse,
)

_llm: Optional[ChatOpenAI] = None


def _get_llm(timeout: float = 12.0) -> Optional[ChatOpenAI]:
    global _llm
    if not OPENAI_API_KEY:
        return None
    if _llm is None:
        _llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0.1, timeout=timeout, max_retries=1)
    return _llm


@tool
def search_card_terms(clauses: List[dict], merchant: str, category: str) -> List[dict]:
    """적용한 규칙의 문서·쪽·조항과 일치하는 원문만 Chroma와 로컬 PDF에서 가져옵니다."""
    return rag.policy_sources(clauses, merchant, category)


@tool
def get_card_status(month: str = REPORT_MONTH) -> dict:
    """SQLite의 월간 승인 내역과 해당 약관으로 실적 및 한도를 계산합니다."""
    return {"cards": db.get_cards_with_aggregates(month)}


@tool
def record_transaction(raw_alert_text: str) -> dict:
    """승인 검증, 중복 확인, 저장 및 월간 한도 재계산을 한 트랜잭션으로 처리합니다."""
    tx, missed, updated = db.record_alert(raw_alert_text)
    return {"tx": tx, "missed": missed, "updated": updated}


@tool
def calculate_benefit(
    amount: int,
    rate_percent: float = 0.0,
    max_tx_amount: Optional[int] = None,
    min_tx_amount: int = 0,
    fixed_amount: int = 0,
    per_tx_cap: Optional[int] = None,
    remaining_monthly_cap: Optional[int] = None,
    point_to_won_ratio: float = 1.0,
) -> dict:
    """
    결제 금액과 카드 약관 조건을 바탕으로 정확한 혜택(포인트/할인액)과 원화 환산액을 계산합니다.
    - rate_percent: 혜택률 백분율(%) 단위 (예: 5% 적립이면 반드시 5.0, 3%면 3.0, 0.5%면 0.5 입력. 절대 0.05처럼 소수로 넣지 마세요!)
    - max_tx_amount: '1회 이용금액 최대 OO만원까지 적용' 조건이 있을 때 그 금액 (원, 예: 5만원이면 50000)
    - min_tx_amount: '건당 최소 OO원 이상 결제 시' 조건이 있을 때 그 금액 (원)
    - fixed_amount: 정액 할인/적립 금액 (비율 혜택이면 0)
    - per_tx_cap: '건당 최대 OO원/포인트 할인·적립' 제한이 있을 때 그 한도
    - remaining_monthly_cap: 이번 달 남은 월 한도 (없으면 null)
    - point_to_won_ratio: 포인트 1단위당 원화 가치 (일반 1.0, 현대 M포인트 H-Coin은 0.6667)
    """
    if amount <= 0 or (min_tx_amount > 0 and amount < min_tx_amount):
        return {
            "eligible_amount": 0,
            "reward": 0,
            "expected_discount_won": 0,
            "effective_rate": 0.0,
            "applied_cap_note": f"건당 최소 결제 금액 {min_tx_amount:,}원 미달" if min_tx_amount > 0 else "결제 금액 0원",
        }
    # Defensive guard: if LLM accidentally passed a decimal fraction (e.g. 0.05 instead of 5.0), normalize to percent
    if 0 < rate_percent < 0.15:
        rate_percent = round(rate_percent * 100.0, 4)
    eligible_amount = min(amount, max_tx_amount) if (max_tx_amount and max_tx_amount > 0) else amount
    if fixed_amount > 0:
        raw_reward = int(fixed_amount)
    elif rate_percent > 0:
        raw_reward = int((eligible_amount * rate_percent) // 100)
    else:
        raw_reward = 0
    reward = raw_reward
    notes = []
    if max_tx_amount and max_tx_amount > 0 and amount > max_tx_amount:
        notes.append(f"1회 최대 이용금액 {max_tx_amount:,}원 한도 적용")
    if per_tx_cap is not None and per_tx_cap >= 0 and reward > per_tx_cap:
        reward = int(per_tx_cap)
        notes.append(f"건당 최대 혜택 {per_tx_cap:,}원 한도 적용")
    if remaining_monthly_cap is not None and remaining_monthly_cap >= 0 and reward > remaining_monthly_cap:
        reward = int(remaining_monthly_cap)
        notes.append(f"잔여 월 한도 {remaining_monthly_cap:,}원 적용")
    expected_won = int(round(reward * point_to_won_ratio))
    eff_rate = round((reward / amount) * 100.0, 2) if amount > 0 else 0.0
    return {
        "eligible_amount": int(eligible_amount),
        "reward": int(reward),
        "expected_discount_won": int(expected_won),
        "effective_rate": eff_rate,
        "applied_cap_note": " · ".join(notes) if notes else "정상 적용",
    }


def _read_full_pdf_page(pdf_id: str, filename: str, page: int) -> str:
    """Read full clean text of a single PDF page from Chroma chunks (pdftotext/Vision-cleaned), falling back to PDF."""
    if pdf_id and page > 0:
        try:
            rows = rag._get_vectorstore().get(
                where={"$and": [{"pdf_id": pdf_id}, {"page": page}]},
                include=["metadatas", "documents"],
            )
            metas = rows.get("metadatas") or []
            docs = rows.get("documents") or []
            ids = rows.get("ids") or []
            # Sort by chunk index so page reads in original top-to-bottom order
            def _chunk_idx(cid: str) -> int:
                tail = cid.rsplit("_", 1)[-1]
                return int(tail) if tail.isdigit() else 0
            ordered = sorted(zip(ids, metas, docs), key=lambda x: _chunk_idx(str(x[0])))
            parts = [str((m or {}).get("raw_text") or d or "").strip() for _id, m, d in ordered if (m or d)]
            joined = "\n".join(p for p in parts if p)
            if joined and rag._korean_ratio(joined) >= 0.05:
                return joined
        except Exception:
            pass
    if not filename or page <= 0:
        return ""
    path = rag.PDF_DIR / filename
    try:
        modified = path.stat().st_mtime_ns
        txt = rag._normalize_page(rag._page_text(filename, page, modified))
        return txt if rag._korean_ratio(txt) >= 0.05 else ""
    except OSError:
        return ""


@tool
def lookup_card_clause(pdf_id: str, query: str) -> List[dict]:
    """특정 카드 PDF(pdf_id)에서 1회 이용금액 한도, 월 한도, 제외 조건 등 추가 약관 원문(해당 페이지 전체)을 검색합니다."""
    hits = rag.search_terms(query=query, ordered_pdf_ids=[pdf_id], merchant=query, category="", k=2)
    pdf_rec = db.get_pdf_by_id(pdf_id)
    fname = pdf_rec["filename"] if pdf_rec else ""
    out = []
    seen_pages = set()
    for h in hits:
        pg = h["page"]
        if pg in seen_pages:
            continue
        seen_pages.add(pg)
        full_pg = _read_full_pdf_page(pdf_id, fname, pg)
        out.append({"page": pg, "text": full_pg[:3200] if full_pg else h["snippet"]})
    return out


# 0. 실제 PDF 약관 → 카드 프로필 + 할인 규칙 자동 추출
# =====================================================================


def extract_card_profile_from_pdf(filename: str, full_text: str, existing_count: int = 0) -> dict:
    """
    Use gpt-4o-mini Structured Output to extract card metadata and benefit rules from real PDF text.
    """
    clean_name = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
    clean_name = re.sub(r"[_-]+", " ", clean_name).strip() or "신규 카드"

    if not full_text or len(full_text.strip()) < 30:
        raise ValueError(
            "PDF에서 텍스트를 읽을 수 없습니다. 텍스트가 포함된 실제 카드 상품설명서 PDF를 업로드해 주세요."
        )

    llm = _get_llm(timeout=60.0)
    if llm is None:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않아 PDF 약관을 분석할 수 없습니다.")

    # Use up to 40,000 chars so long 16+ page manuals capture all benefit tables and exclusion clauses
    excerpt = full_text[:40000]
    structured_llm = llm.with_structured_output(LLMExtractedCardProfile)
    prompt = (
        "당신은 한국 신용·체크카드 상품설명서(약관) 정밀 분석 전문가입니다.\n"
        "아래 카드 상품설명서 본문을 꼼꼼히 읽고 카드 정보와 업종별 할인·적립·캐시백 규칙, 그리고 혜택 제외 / 실적 제외 기준을 정확히 구분해서 추출하세요.\n\n"
        "주의사항:\n"
        "1. benefit_type & reward_unit & point_to_won_ratio:\n"
        "   - 청구/결제일 할인이면 benefit_type='할인', reward_unit='원 할인', point_to_won_ratio=1.0\n"
        "   - 포인트/머니 적립이면 benefit_type='적립', reward_unit='M포인트'/'페이북 머니'/'하나머니'/'포인트' 등 약관 명칭 그대로\n"
        "   - 현대카드 M포인트처럼 H-Coin 300M=200원 환산 규정이 있으면 point_to_won_ratio=0.6667, 그 외 1:1 포인트는 1.0\n"
        "   - 캐시백이면 benefit_type='캐시백', reward_unit='원 캐시백', point_to_won_ratio=1.0\n"
        "2. target_spending & spending_basis:\n"
        "   - 혜택을 받기 위한 최소 실적 기준(예: 30만원이면 300000). 실적 조건이 없으면 0.\n"
        "   - 지난달 실적이면 spending_basis='전월', 당월 이용금액이면 '당월', 매주 평일 실적이면 '주간'.\n"
        "3. benefit_excluded_categories vs perf_excluded_categories (매우 중요!):\n"
        "   - 약관에서 '적립 제외 / 할인 제외' 항목과 '전월실적 제외 / 당월 이용금액 합산 제외' 항목을 반드시 분리해서 읽으세요.\n"
        "   - 예: 현대카드 M BOOST는 '적립 제외'에는 국세·지방세·공과금이 있지만, '당월 이용금액 합산 제외'에는 카드론·현금서비스·연회비·수수료·이자만 있으므로 perf_excluded_categories에 '세금'을 넣지 마세요!\n"
        "   - 반대로 LOCA 365, BC 페이북, 롯데 Weekly처럼 실적 제외 항목에 국세·지방세가 명시되어 있으면 perf_excluded_categories에 '세금'을 반드시 포함하세요.\n"
        "4. category_rules: 약관에 실제로 존재하는 주요 혜택 업종(카페, 배달, 편의점, 쇼핑, 마트, 교통, 공과금, 통신, 구독, 영화, 주유, 기타 등)을 빠짐없이 추출하세요.\n"
        "   - 업종별로 benefit_type('할인'/'적립'/'캐시백'), rate(%), fixed_amount(정액 원), min_amount(건당 최소결제금액, 전월실적 넣지 말 것!), monthly_cap(업종별 월 한도, 없으면 null), only_merchants(특정 가맹점 한정), is_performance_counted(혜택 적용 건의 실적 인정 여부)를 정확히 추출하세요.\n"
        "   - 정액 혜택(예: 스트리밍 1,500원 할인)은 rate=0.0, fixed_amount=1500으로 기록하세요.\n"
        "   - 본 서비스는 현장(오프라인) 결제 기준이므로, 온라인 전용(온라인 쇼핑몰·온라인 간편결제·앱/웹 결제 한정 등) 할인·적립률은 제외하고 오프라인 매장 결제 기준의 혜택률만 추출하세요. (단, 배달앱·구독·공과금/통신처럼 본래 비대면 결제인 업종은 예외)\n"
        "   - benefit_excluded_categories에 포함된 항목(예: 국세·지방세 제외인데 '세금' 카테고리)은 절대 category_rules에 넣지 마세요!\n"
        "5. main_benefits: 대시보드 칩으로 보여줄 핵심 혜택 3~5개 (각 10자 내외).\n\n"
        f"파일명: {filename}\n"
        f"상품설명서 본문:\n{excerpt}"
    )

    profile: LLMExtractedCardProfile = structured_llm.invoke(prompt)

    benefit_excl_list = list(profile.benefit_excluded_categories or ["세금"])
    tax_is_excl = any(k in "".join(benefit_excl_list) for k in ("세금", "국세", "지방세"))

    rules_list = []
    for cr in profile.category_rules:
        if cr.rate <= 0 and cr.fixed_amount <= 0:
            continue
        if cr.category in benefit_excl_list or (cr.category == "세금" and tax_is_excl):
            continue
        # Defensive guards against LLM confusing 전월실적 with 건당 최소금액 or 0 cap
        safe_min = 0 if cr.min_amount >= 100000 else int(cr.min_amount)
        safe_cap = None if (cr.monthly_cap is not None and cr.monthly_cap <= 0) else cr.monthly_cap
        rules_list.append({
            "category": cr.category,
            "benefit_type": cr.benefit_type or profile.benefit_type,
            "rate": min(float(cr.rate), 50.0),
            "fixed_amount": int(cr.fixed_amount or 0),
            "min": safe_min,
            "only": cr.only_merchants,
            "cap": safe_cap,
            "counted": cr.is_performance_counted,
        })

    card_name = (profile.card_name or "").strip() or clean_name
    issuer = (profile.issuer or "").strip() or card_name.split(" ")[0].replace("카드", "")
    color = rules.pick_card_color(issuer, card_name, existing_count)
    tags = [t.strip() for t in (profile.main_benefits or []) if t.strip()][:5]
    if not tags:
        tags = ["약관 학습 완료"]

    return {
        "card_name": card_name,
        "issuer": issuer,
        "card_type": (profile.card_type or "보유 카드").strip(),
        "color": color,
        "annual_fee": int(profile.annual_fee),
        "target_spending": int(profile.target_spending),
        "max_discount": int(profile.max_discount),
        "main_benefits": tags,
        "rules_obj": {
            "benefit_type": profile.benefit_type,
            "reward_unit": (profile.reward_unit or "원 할인").strip(),
            "point_to_won_ratio": round(float(profile.point_to_won_ratio or 1.0), 4),
            "spending_basis": profile.spending_basis or "전월",
            "benefit_excluded": list(profile.benefit_excluded_categories or ["세금"]),
            "perf_excluded": list(profile.perf_excluded_categories or []),
            "rules": rules_list,
        },
    }


# =====================================================================
# 1. 결제 추천 에이전트 (POST /api/recommend)
# =====================================================================


def reward_label(tx):
    if tx["reward_unit"] == "M포인트":
        return f"{tx['reward']:,} M포인트 (H-Coin 기준 약 {rules.won(tx['discount'])})"
    return f"{tx['reward']:,}{tx['reward_unit']}"


def payment_input(merchant):
    # An optional date in the existing field lets the demo exercise weekend rates.
    merchant = merchant.strip()
    now = datetime.now()
    day = benefits.DEMO_DATE
    prefix = re.match(r"^(\d+)/(\d+)\s+", merchant)
    if prefix:
        stamp = rules.alert_timestamp(int(prefix[1]), int(prefix[2]), now.hour, now.minute)
        day = datetime.fromisoformat(stamp).date()
        merchant = merchant[prefix.end():].strip()
    if not merchant or re.search(r"[\d,]+\s*원|승인|취소|환불", merchant):
        raise ValueError("가맹점과 결제 방식만 입력하고 금액은 아래 칸에 입력해 주세요.")
    return merchant, f"{day} {now:%H:%M:%S}"


_CALC_AGENT_SYSTEM_PROMPT = (
    "당신은 신용·체크카드 약관 정밀 계산 AI 에이전트입니다.\n"
    "각 카드의 실제 약관 PDF 원문에서 1회 최대 이용금액 한도(예: '1회 이용금액 최대 5만원까지'), "
    "건당 최소 결제금액, 건당 최대 할인/적립 한도, 잔여 월 한도, 제외 조건을 꼼꼼히 읽은 뒤, "
    "반드시 `calculate_benefit` 도구를 호출해서 정확한 혜택(reward)과 원화 환산액(expected_discount)을 계산하세요.\n"
    "규칙:\n"
    "1. 암산하지 말고, 혜택이 적용되는 모든 카드에 대해 반드시 `calculate_benefit` 도구를 호출하세요.\n"
    "2. 약관 원문에 '1회 이용금액 최대 OO만원까지'가 있으면 반드시 `max_tx_amount`에 그 금액(원)을 넣어 호출하세요.\n"
    "3. 약관 원문에 '건당 최대 OO원/포인트'가 있으면 `per_tx_cap`에 넣으세요.\n"
    "4. 약관 원문에 한도·제외 정보가 부족하면 `lookup_card_clause` 도구로 추가 검색할 수 있습니다.\n"
    "5. 세금(국세·지방세)이나 약관상 제외 항목이면 reward=0, expected_discount=0으로 설정하고 실적 인정 여부를 정확히 판정하세요.\n"
    "6. 최종 응답은 제공된 카드별 `card_name`을 정확히 유지하고, 도구 계산 결과를 절대 임의로 바꾸지 마세요."
)


def _refine_generic_cards_with_agent(
    llm: ChatOpenAI,
    options: List[dict],
    merchant: str,
    category: str,
    amount: int,
    preference: str,
) -> Tuple[List[dict], Dict[str, dict], int]:
    """
    Use LangChain `create_agent` with `calculate_benefit` & `lookup_card_clause` tools
    to refine generic/newly-uploaded PDF cards so non-standard clauses (e.g. '1회 최대 5만원')
    are accurately computed and ranked.
    Returns (re-sorted options, pre-fetched rag hit by card_name, tool_call_count).
    """
    generic_opts = [e for e in options if not e["card"]["kind"] and e["card"].get("pdf_id")]
    if not generic_opts:
        return options, {}, 0

    prefetched_hits: Dict[str, dict] = {}
    card_blocks = []
    for e in generic_opts:
        c = e["card"]
        pid = c["pdf_id"]
        found = rag.search_terms(
            query=f"{merchant} {category} 할인 적립 1회 이용금액 한도 제외",
            ordered_pdf_ids=[pid],
            merchant=merchant,
            category=category,
            k=2,
        )
        if found:
            scored = rag._score_sources(found, merchant, category, amount)
            prefetched_hits[c["name"]] = scored[0]
        # Pass the FULL text of the matched PDF page(s) so '※ 최대 OO만원', monthly cap tables, and footnotes are NEVER truncated!
        fname = c.get("filename") or ""
        page_blocks = []
        seen_pgs = set()
        for f in found:
            pg = f["page"]
            if pg in seen_pgs:
                continue
            seen_pgs.add(pg)
            full_pg = _read_full_pdf_page(pid, fname, pg)
            page_blocks.append(f"  - [p.{pg} 전체 원문]\n    {(full_pg[:3200] if full_pg else f['snippet'])}")
        clause_text = "\n".join(page_blocks) or "  - (검색된 원문 없음)"
        max_disc = int(c.get("max_discount") or 0)
        rem_cap = max(0, max_disc - int(c.get("used_discount") or 0)) if max_disc > 0 else None
        ratio = float((c.get("rules") or {}).get("point_to_won_ratio") or 1.0)
        card_blocks.append(
            f"- 카드명: {c['name']} (pdf_id={pid})\n"
            f"  혜택 단위: {e['reward_unit']} (원화 환산비율={ratio})\n"
            f"  실적 현황: 결제 전 {c['current_spending']:,}원 / 목표 {c['target_spending']:,}원\n"
            f"  잔여 월 통합 한도: {f'{rem_cap:,}원' if rem_cap is not None else '제한 없음 또는 약관 기준'}\n"
            f"  1차 규칙 추정: reward={e['reward']}, expected_discount={e['discount']}, note={e['note']}\n"
            f"  검색된 약관 원문:\n{clause_text}"
        )

    user_msg = (
        f"결제 요청: 가맹점 '{merchant}' (업종: {category}), 결제 금액 {amount:,}원\n"
        f"아래 {len(generic_opts)}개 카드의 약관 원문을 읽고 1회 이용금액 한도·건당 한도·제외 조건을 확인한 뒤, "
        "`calculate_benefit` 도구를 호출해 각 카드의 최종 혜택과 요약을 산출하세요.\n\n"
        + "\n\n".join(card_blocks)
    )

    tool_calls = 0
    try:
        agent_graph = create_agent(
            model=llm,
            tools=[calculate_benefit, lookup_card_clause],
            system_prompt=_CALC_AGENT_SYSTEM_PROMPT,
            response_format=AgentEvaluationResult,
        )
        res = agent_graph.invoke(
            {"messages": [{"role": "user", "content": user_msg}]},
            config={"recursion_limit": 12},
        )
        for msg in res.get("messages") or []:
            tc = getattr(msg, "tool_calls", None)
            if tc:
                tool_calls += len(tc)
        structured: Optional[AgentEvaluationResult] = res.get("structured_response")
        if structured and structured.card_adjustments:
            adj_by_name = {a.card_name.strip(): a for a in structured.card_adjustments}
            for e in options:
                cname = e["card"]["name"]
                adj = adj_by_name.get(cname)
                if adj is None:
                    continue
                e["reward"] = int(adj.reward)
                e["discount"] = int(adj.expected_discount)
                e["counted"] = bool(adj.is_performance_counted)
                e["note"] = adj.note.strip() or e["note"]
                if adj.summary and len(adj.summary.strip()) >= 10:
                    e["agent_summary"] = adj.summary.strip()
                c_obj = e["card"]
                after_sp = c_obj["current_spending"] + (amount if e["counted"] else 0)
                e["remaining"] = max(0, c_obj["target_spending"] - after_sp)

            def _sort_key(e):
                has_benefit = e["discount"] > 0
                matches_pref = (preference in ("discount", "point")) and (e.get("benefit_group") == preference)
                return (
                    1 if (has_benefit and matches_pref) else 0,
                    1 if has_benefit else 0,
                    e["discount"],
                    1 if e["counted"] else 0,
                    1 if matches_pref else 0,
                    e["gap"],
                )

            options = sorted(options, key=_sort_key, reverse=True)
    except Exception:
        pass

    return options, prefetched_hits, tool_calls


def recommend_payment_agent(merchant: str, amount: int, preference: str = "auto") -> RecommendResponse:
    merchant, stamp = payment_input(merchant)
    cards = get_card_status.invoke({"month": REPORT_MONTH})["cards"]
    if not cards:
        raise ValueError("등록된 카드가 없어요. [내 카드] 탭에서 먼저 카드를 등록해 주세요.")
    category = rules.categorize_keyword(merchant)
    options = benefits.rank(cards, merchant, category, amount, stamp, preference=preference)

    llm = _get_llm()
    prefetched_hits: Dict[str, dict] = {}
    agent_tool_calls = 0
    if llm is not None:
        options, prefetched_hits, agent_tool_calls = _refine_generic_cards_with_agent(
            llm, options, merchant, category, amount, preference
        )

    best = options[0]
    card = best["card"]
    # The retrieval tool receives the actual pricing decision, including tier
    # and cap state. Never infer the applied rate from nearby numbers in a PDF.
    clauses = []
    generic_cards_to_search = []
    # Show specific exclusions before generic minimum-spend conditions.
    generic = {"50만원미만시적립제외", "전월실적40만원", "지난달", "평일이용실적", "페이북결제"}
    comparisons = sorted(options[1:], key=lambda e: (not e["reward"], e["anchor"] in generic))
    for e in [best, *comparisons]:
        product = e["card"]
        if not product["kind"]:
            if product.get("pdf_id") and (e is best or e["reward"] > 0 or not best["reward"]):
                generic_cards_to_search.append(e)
            continue
        if not e["anchor"]:
            continue
        if e is not best and not e["reward"]:
            if best["reward"] or e.get("unmatched") or e["anchor"] in ("페이북결제", "평일이용실적"):
                continue
            if e["anchor"] == "쿠팡이츠" and "쿠팡" not in merchant:
                continue
        fields = ("anchor", "page", "reward", "amount", "bucket", "tier", "bp", "bonus",
                  "base_anchor", "cap_left", "unmatched")
        clauses.append({k: e[k] for k in fields if k in e} | dict(
            pdf_id=product["pdf_id"], filename=product["filename"],
            card_name=product["name"], kind=product["kind"], winner=e is best))
    hits = search_card_terms.invoke(dict(clauses=clauses, merchant=merchant, category=category)) if clauses else []

    # Fallback RAG search for newly-uploaded/generic PDF cards (kind == "") so the winning card always has its own source!
    if generic_cards_to_search:
        existing_names = {h["card_name"] for h in hits}
        generic_hits = []
        for ge in generic_cards_to_search:
            gcard = ge["card"]
            if gcard["name"] in existing_names:
                continue
            hit_item = prefetched_hits.get(gcard["name"])
            if hit_item is None:
                found = rag.search_terms(
                    query=f"{merchant} {category} 할인 적립 혜택 실적 제외",
                    ordered_pdf_ids=[gcard["pdf_id"]],
                    merchant=merchant,
                    category=category,
                    k=1,
                )
                if found:
                    hit_item = rag._score_sources(found, merchant, category, amount)[0]
            if hit_item:
                if ge is best:
                    generic_hits.insert(0, hit_item)
                else:
                    generic_hits.append(hit_item)
                existing_names.add(gcard["name"])
        if generic_hits:
            if generic_hits[0]["card_name"] == card["name"]:
                hits = (generic_hits[:1] + hits + generic_hits[1:])[:3]
            else:
                hits = (hits + generic_hits)[:3]
    # Distinguish a quoted rule from the decision based on wallet history.
    all_decisions = {e["card"]["name"]: e for e in options}
    decisions = dict(all_decisions)
    option_by_hit = []
    for hit in hits:
        option = decisions.pop(hit["card_name"], None)
        option_by_hit.append(option)
        hit["discount_rate"] = round(100 * option["discount"] / amount, 2) if option else None
        if option and not option["reward"]:
            status = "실적 인정" if option["counted"] else "실적 제외"
            hit["application"] = f"{option['note']} · 혜택 0원"
            if "실적 제외" not in option["note"]:
                hit["application"] += f" · {status}"
        elif option and option is best:
            hit["application"] = f"{amount:,}원 결제 시 {reward_label(option)}"
            if "한도" in option["note"]:
                hit["application"] += f" · {option['note']}"

    # Grounded LLM plain-Korean summary for each RAG source (online only; offline falls back to verbatim snippet)
    if llm is not None and hits:
        try:
            ctx_lines = []
            for idx, (hit, opt) in enumerate(zip(hits, option_by_hit), start=1):
                if opt:
                    c_opt = opt["card"]
                    cur_sp = int(c_opt.get("current_spending") or 0)
                    tgt_sp = int(c_opt.get("target_spending") or 0)
                    rem_sp = int(opt.get("remaining") or 0)
                    rate_val = hit["discount_rate"]
                    after_sp = cur_sp + amount if opt["counted"] else cur_sp
                    if c_opt.get("kind") == "weekly":
                        spend_status = f"이번 주 평일 실적={rules.won(cur_sp)} (주말 캐시백 기준: 5만·10만·20만원)"
                    elif tgt_sp > 0:
                        spend_status = (
                            f"결제 전 실적={rules.won(cur_sp)} / 목표 {rules.won(tgt_sp)}, "
                            f"결제 후 실적={rules.won(after_sp)} (목표까지 남은 금액 {rules.won(rem_sp)})"
                        )
                    else:
                        spend_status = f"현재 실적={rules.won(cur_sp)} (별도 최소 실적 기준 없음)"
                    calc_line = (
                        f"예상 혜택={reward_label(opt)} (환산 {rules.won(opt['discount'])}, 혜택률 {rate_val}%), "
                        f"이번 결제 실적 반영 여부={'실적 인정(반영됨)' if opt['counted'] else '실적 제외(반영 안 됨)'}, "
                        f"{spend_status}, "
                        f"판정={opt['note']}, 적용 결과={hit.get('application', '')}"
                    )
                else:
                    ref_opt = all_decisions.get(hit["card_name"])
                    ref_note = f" (실제 예상 혜택: {reward_label(ref_opt)})" if ref_opt else ""
                    calc_line = (
                        f"같은 카드의 보충 약관 근거{ref_note}. "
                        "혜택이 0원이라거나 적립이 없다고 쓰지 말고, 아래 약관 원문의 보충 기준(환산 비율·월 한도·제외 기준 등)만 2문장으로 명확히 설명하세요."
                    )
                ctx_lines.append(
                    f"{idx}. [{hit['card_name']} p.{hit['page']}]\n"
                    f"   - 확정 계산: {calc_line}\n"
                    f"   - 약관 원문 발췌: {hit['snippet']}"
                )
            summary_prompt = (
                "당신은 신용카드 약관 해설 AI입니다.\n"
                f"가맹점 '{merchant}' (업종: {category}), 결제 금액 {rules.won(amount)}에 대해 아래 {len(hits)}건의 카드별 약관 근거를 "
                "표 기호(|)나 깨진 문구 없이 각 항목당 한국어 3~4문장으로 친절하고 명확하게 요약하세요.\n"
                "각 요약에 반드시 포함할 내용:\n"
                "① 적용/제외 근거: 혜택 적용 또는 제외 이유, 적용 혜택률과 예상 혜택(원/포인트)을 확정 계산 숫자 그대로 명시\n"
                "② 실적 반영 여부(필수!): '이번 결제 OO원은 실적에 반영(인정)됩니다' 또는 '이번 결제는 실적 산정에서도 제외됩니다'를 반드시 명시할 것! "
                "특히 혜택이 0원이지만 실적 인정(반영됨)인 경우, '할인/적립은 제외되지만 이용금액(실적) 합산에는 반영되어 결제 전 OO원에서 결제 후 OO원이 된다'고 분명히 설명할 것\n"
                "③ 추가 참고/주의사항: 약관 원문에 있는 제외 조건이나 상위 실적 구간·활용 팁이 있으면 한 문장으로 덧붙이기\n"
                "반드시 입력된 순서와 개수에 맞춰 작성하고, 확정 계산의 숫자와 판정(실적 인정/제외)을 절대 바꾸지 마세요.\n\n"
                + "\n".join(ctx_lines)
            )
            out_sum: LLMSourceSummaries = llm.with_structured_output(LLMSourceSummaries).invoke(summary_prompt)
            if out_sum and out_sum.source_summaries:
                for hit, sm in zip(hits, out_sum.source_summaries):
                    cleaned = (sm or "").strip()
                    if len(cleaned) >= 10:
                        hit["summary"] = cleaned
        except Exception:
            pass
    warnings = []
    if best["reward"]:
        reason = f"{merchant} · {best['note']}. 예상 혜택은 {reward_label(best)}입니다."
    elif best["counted"]:
        reason = f"{merchant} · {best['note']} · 이번 혜택은 0원입니다."
        peers = [e for e in options if e["counted"] and e["discount"] == best["discount"]]
        if len(peers) == 1:
            why = "실적이 인정되는 유일한 카드입니다."
        elif sum(e["gap"] == best["gap"] for e in peers) > 1:
            why = "목표까지 남은 실적도 같아 먼저 등록한 카드를 선택했습니다."
        else:
            why = f"실적 인정 카드 중 결제 전 목표까지 남은 금액이 {best['gap']:,}원으로 가장 큽니다."
        reason += f" {card['name']} 실적에 반영됩니다. {why}"
    else:
        reason = f"{best['note']} · 보유 카드 모두 이번 결제의 혜택과 인정 실적이 없습니다."
    if preference in ("discount", "point") and best["discount"] > 0 and best.get("benefit_group") != preference:
        pref_lbl = "할인·캐시백 우선" if preference == "discount" else "포인트 적립 우선"
        alt_lbl = "적립형" if best.get("benefit_group") == "point" else "할인·캐시백형"
        warnings.append(f"선택하신 '{pref_lbl}' 카드 중 혜택 대상이 없어, 혜택이 있는 {alt_lbl} 카드를 추천했습니다.")
    if best.get("conditional"):
        warnings.append(
            f"당월 실적 조건부 예상 혜택 · 현재 {card['current_spending']:,}원 (결제 후 {card['current_spending'] + amount:,}원)으로, "
            f"이번 달 말까지 {best['remaining']:,}원 추가 이용 시 적립이 확정됩니다 (50만원 미만 시 적립 제외)."
        )
    if best["bonus"]:
        warnings.append("이번 달 이용액 100만원 달성으로 별도 보너스 1만 M포인트가 예상됩니다.")
    if not hits or hits[0]["card_name"] != card["name"]:
        warnings.append("추천 카드의 약관 원문을 확인하지 못했습니다.")
    if not best["reward"]:
        for e in options[1:]:
            if e["anchor"] == "택시":
                warnings.append("LOCA 365 · 택시와 고속버스는 할인과 실적에서 제외됩니다.")
            elif e["anchor"] and (e["card"]["kind"] == "m" or any(
                    word in e["note"] for word in ("소진", "미달", "미만", "사용 완료"))):
                warnings.append(f"{e['card']['name']} · {e['note']}")
    assumed = [f"{'BC' if c['kind']=='bc' else 'LOCA'} {benefits.DEMO_PRIOR[c['kind']]//10000}만원"
               for c in cards if c["kind"] in benefits.DEMO_PRIOR and c.get("prior") is None]
    if assumed:
        warnings.append("시연 전월 실적 가정 · " + " / ".join(assumed))
    if any(e["card"]["kind"] == "m" and e["bonus"] for e in options[1:]):
        warnings.append("M BOOST 이용 시 월 100만원 보너스 1만M 예상 · 건별 순위와 별도")
    if any(not c["kind"] and not rules.normalize_rules_list(c.get("rules") or {}) for c in cards):
        warnings.append("약관 원본을 확인할 수 없는 카드는 혜택 계산에서 제외됩니다.")
    pref_tag = {"discount": " · 할인·캐시백 우선", "point": " · 포인트 적립 우선"}.get(preference, "")
    return RecommendResponse(
        preference=preference,
        best_card_id=card["id"], best_card_name=card["name"], best_card_color=card["color"],
        best_card_image_url=card.get("image_url") or None,
        reward=best["reward"], reward_unit=best["reward_unit"], expected_discount=best["discount"],
        discount_rate=round(100 * best["discount"] / amount, 2), reason=reason,
        warnings=warnings, is_performance_counted=best["counted"],
        remaining_target_after_payment=best["remaining"], spending_before=card["current_spending"],
        period="이번 주 평일" if card["kind"] == "weekly" else "이번 달",
        merchant=merchant, payment_timestamp=stamp,
        alternatives=[AlternativeCard(card_name=e["card"]["name"], expected_discount=e["discount"],
                                      reward=e["reward"], reward_unit=e["reward_unit"], note=e["note"])
                      for e in options[1:]],
        agent_trace=[
            AgentTraceItem(step="Chroma RAG", detail=f"'{merchant}/{category}' 적용 조건과 일치하는 약관 {len(hits)}건 확인"),
            AgentTraceItem(
                step="SQLite Tool",
                detail=(
                    f"보유 카드 {len(cards)}종 실적·한도 비교{pref_tag}"
                    + (f" · create_agent 계산기 툴 {agent_tool_calls}회 호출" if agent_tool_calls else "")
                ),
            ),
            AgentTraceItem(step="Pydantic Output", detail=f"추천 결과 생성 완료 · {card['name']}"),
        ], rag_sources=[RagSourceItem(**h) for h in hits],
    )


def notify_payment_agent(raw_alert_text: str) -> NotifyResponse:
    stored = record_transaction.invoke({"raw_alert_text": raw_alert_text})
    tx, missed = stored["tx"], stored["missed"]
    note = tx["note"]
    if tx["reward"]:
        note += " · " + reward_label(tx)
    if tx["benefit_change"] != tx["discount"]:
        note += f" · 다른 거래의 실적·한도까지 다시 계산한 월간 혜택 변동 {tx['benefit_change']:+,}원"
    if missed:
        note += f" · {missed['better_card']} 이용 시 월간 혜택 약 {rules.won(missed['missed_amount'])} 증가 가능"
    return NotifyResponse(
        transaction_id=tx["id"],
        parsed=ParsedAlert(**{**tx, "applied_discount": tx["discount"], "note": note}),
        updated_dashboard=DashboardResponse(**stored["updated"]),
    )


def strategy_tip(cards, cases):
    """Let the model select a verified tip without generating new terms or figures."""
    tips = {
        "loca": "LOCA 365는 배달앱 공식 결제와 통신요금 자동납부 등 항목별 조건과 한도를 따로 확인하세요.",
        "bc": "페이북카드의 종합몰·패션몰·생활몰은 각각의 한도와 통합 한도를 함께 확인하세요.",
        "m": "M BOOST는 당월 이용액에 따라 기본 적립률이 바뀌고, 5% 적립 한도는 기본 적립과 별도로 관리됩니다.",
        "weekly": "Weekly는 같은 주 월요일부터 금요일까지의 실적으로 토·일요일 캐시백 비율을 정합니다.",
    }
    available = [c for c in cards if c["kind"] in tips]
    if not available:
        top_c = max(cards, key=lambda c: c.get("total_spent", 0), default=None)
        if not top_c:
            return ""
        main_b = ", ".join((top_c.get("main_benefits") or [])[:2]) or "주요 업종 혜택"
        return f"{top_c['name']}의 {main_b} 조건과 월간 실적 기준({rules.won(top_c.get('target_spending', 0))})을 함께 확인하세요."
    # Offline default is the card with the largest feasible missed opportunity.
    choice = next((c for c in available if cases and c["name"] == cases[0]["better_card"]), available[0])
    llm = _get_llm()
    if llm is not None and len(available) > 1:
        prompt = "다음 약관 안내 중 시연 월간 리포트에서 가장 유용한 문구 번호를 고르세요.\n"
        prompt += "\n".join(f"{i}. {tips[c['kind']]} 사용액 {c['total_spent']}원, 추가 혜택 추정 "
                            f"{sum(v['missed_amount'] for v in cases if v['better_card']==c['name'])}원"
                            for i, c in enumerate(available))
        try:
            index = llm.with_structured_output(StrategyChoice).invoke(prompt).card_index
            if 0 <= index < len(available):
                choice = available[index]
        except Exception:
            pass
    return tips[choice["kind"]]


def _simulate_card_monthly_benefit(pdf_rec: dict, transactions: List[dict]) -> Tuple[int, int, List[str]]:
    """Simulate monthly benefit for an unowned candidate PDF card over actual transactions."""
    kind = benefits.edition(pdf_rec.get("filename"))
    if kind:
        sim_card = {
            "id": pdf_rec["id"],
            "name": pdf_rec["card_name"],
            "kind": kind,
            "prior": None,
            "target_spending": int(pdf_rec.get("target_spending") or 0),
            "max_discount": int(pdf_rec.get("max_discount") or 0),
            "main_benefits": pdf_rec.get("extracted_tags") or [],
            "rules": pdf_rec.get("rules_obj") or {},
        }
        settled = benefits.settle(sim_card, transactions)
        total_sim = int(settled["used_discount"])
        total_extra = sum(
            max(0, int(st["discount"]) - int(orig.get("discount", 0)))
            for st, orig in zip(
                settled["transactions"],
                sorted(transactions, key=lambda t: t["timestamp"]),
            )
        )
        matched_cats = list(dict.fromkeys(
            st["category"] for st in settled["transactions"] if int(st["discount"]) > 0
        ))
        return total_sim, total_extra, matched_cats

    rules_obj = pdf_rec.get("rules_obj") or {}
    max_discount = int(pdf_rec.get("max_discount") or 0)
    remaining_total = max_discount if max_discount > 0 else 10**9
    cat_used: dict = {}
    total_sim = 0
    total_extra = 0
    matched_cats: List[str] = []

    for tx in transactions:
        cat = tx["category"]
        merchant = tx["merchant"]
        amount = int(tx["amount"])
        cur_disc = int(tx.get("discount") or 0)

        rule = rules.find_best_rule(rules_obj, merchant, cat)
        if not rule:
            continue
        only_list = rule.get("only") or []
        if only_list and not any(m.lower() in merchant.lower() for m in only_list):
            continue
        min_amt = int(rule.get("min") or 0)
        if min_amt > 0 and amount < min_amt:
            continue
        rate = float(rule.get("rate") or 0.0)
        if rate <= 0:
            continue

        raw_disc = int(amount * rate / 100.0)
        cat_cap = rule.get("cap")
        if cat_cap is not None and int(cat_cap) > 0:
            rem_cat = max(0, int(cat_cap) - cat_used.get(cat, 0))
            raw_disc = min(raw_disc, rem_cat)
        applied = min(raw_disc, remaining_total)
        if applied <= 0:
            continue

        cat_used[cat] = cat_used.get(cat, 0) + applied
        remaining_total -= applied
        total_sim += applied
        if applied > cur_disc:
            total_extra += applied - cur_disc
        if cat not in matched_cats:
            matched_cats.append(cat)

    return total_sim, total_extra, matched_cats


def _recommend_new_card_two_stage(cards: List[dict], transactions: List[dict]) -> BmRecommendedCard:
    """2-Stage New Card Recommendation: Stage 1 Chroma RAG retrieval -> Stage 2 deterministic simulation."""
    owned_pdf_ids = {c["pdf_id"] for c in cards if c.get("pdf_id")}
    owned_names = {c["name"].replace(" ", "").upper() for c in cards}

    cat_spend: dict = {}
    merchant_spend: dict = {}
    for tx in transactions:
        cat_spend[tx["category"]] = cat_spend.get(tx["category"], 0) + int(tx["amount"])
        merchant_spend[tx["merchant"]] = merchant_spend.get(tx["merchant"], 0) + int(tx["amount"])

    top_cats = [k for k, _v in sorted(cat_spend.items(), key=lambda x: x[1], reverse=True) if k != "기타"][:3]
    top_merchants = [k for k, _v in sorted(merchant_spend.items(), key=lambda x: x[1], reverse=True)][:3]
    query_terms = " ".join(top_cats + top_merchants) or "카페 배달 편의점 대중교통"
    query = f"{query_terms} 업종별 할인 적립 혜택"

    rag_candidates = rag.retrieve_candidate_pdfs(
        query=query,
        exclude_pdf_ids=list(owned_pdf_ids),
        top_k=20,
    )

    candidate_pairs: List[Tuple[dict, float]] = []
    seen_pids = set()
    for rc in rag_candidates:
        pdf_rec = db.get_pdf_by_id(rc["pdf_id"])
        if not pdf_rec or pdf_rec["card_name"].replace(" ", "").upper() in owned_names:
            continue
        seen_pids.add(pdf_rec["id"])
        candidate_pairs.append((pdf_rec, float(rc["score"])))

    if not candidate_pairs:
        for p in db.list_pdfs():
            if p["id"] in owned_pdf_ids or p["id"] in seen_pids:
                continue
            if p["card_name"].replace(" ", "").upper() in owned_names:
                continue
            pdf_rec = db.get_pdf_by_id(p["id"])
            if pdf_rec:
                candidate_pairs.append((pdf_rec, 0.0))

    if not candidate_pairs:
        return BmRecommendedCard(
            card_name="추천 가능한 미보유 카드 없음",
            expected_extra_yearly_benefit=0,
            reason="약관 DB에 미보유 카드 PDF를 추가로 업로드하면 RAG 검색 + 소비 패턴 시뮬레이션으로 맞춤 카드를 추천해 드립니다.",
        )

    scored_candidates = []
    for pdf_rec, sim_score in candidate_pairs:
        sim_monthly, extra_monthly, matched_cats = _simulate_card_monthly_benefit(pdf_rec, transactions)
        annual_fee = int(pdf_rec.get("annual_fee") or 0)
        base_monthly = extra_monthly if extra_monthly > 0 else sim_monthly
        yearly_net = max(0, base_monthly * 12 - annual_fee)
        scored_candidates.append(
            {
                "pdf": pdf_rec,
                "sim_score": sim_score,
                "yearly_net": yearly_net,
                "sim_monthly": sim_monthly,
                "matched_cats": matched_cats,
            }
        )

    scored_candidates.sort(key=lambda x: (x["yearly_net"], x["sim_monthly"], x["sim_score"]), reverse=True)
    best = scored_candidates[0]
    best_pdf = best["pdf"]
    cat_label = ", ".join(best["matched_cats"][:3] or top_cats[:3] or ["주요 업종"])
    sim_tag = f" (RAG 유사도 {best['sim_score']:.2f})" if best["sim_score"] > 0 else ""

    reason = (
        f"이번 달 주요 소비 업종({cat_label})을 기준으로 미보유 약관 DB에서 1차 유사도 검색{sim_tag} 후 "
        f"실제 결제 내역을 시뮬레이션한 결과, 연회비({rules.won(int(best_pdf.get('annual_fee') or 0))})를 제외하고도 "
        f"연 약 {rules.won(best['yearly_net'])}의 순혜택이 기대됩니다."
    )
    return BmRecommendedCard(
        card_name=best_pdf["card_name"],
        expected_extra_yearly_benefit=best["yearly_net"],
        reason=reason,
    )


def monthly_report_agent() -> MonthlyReportResponse:
    cards = db.get_cards_with_aggregates(REPORT_MONTH)
    if not cards:
        raise ValueError("등록된 카드가 없어요. [내 카드] 탭에서 먼저 카드를 등록해 주세요.")

    transactions = [tx for c in cards for tx in c["transactions"]]
    total_spent = sum(c["total_spent"] for c in cards)
    total_benefit = sum(c["used_discount"] for c in cards)
    missed_total, top_missed = db.get_missed_benefits_summary(REPORT_MONTH, cards)
    diagnostics = rules.diagnose_cards(cards)

    if total_spent == 0:
        default_strategy = "아직 이번 달 결제 내역이 없습니다. 모바일 화면에서 결제 추천을 받거나 승인 알림을 입력해 데이터를 쌓아보세요."
    else:
        default_strategy = (
            f"이번 달 총 {rules.won(total_spent)} 결제하여 {rules.won(total_benefit)}의 혜택이 예상됩니다. "
            f"실적과 한도를 다시 계산한 결제 변경 시나리오에서 추가 혜택은 {rules.won(missed_total)}입니다."
        )

    strategy_summary = default_strategy
    if total_spent:
        strategy_summary += " " + strategy_tip(cards, top_missed)
        if any(c["kind"] == "m" for c in cards):
            strategy_summary += " M포인트는 H-Coin 교환 기준으로 환산합니다."

    bm_rec = _recommend_new_card_two_stage(cards, transactions)

    return MonthlyReportResponse(
        month=REPORT_MONTH,
        total_spent=total_spent,
        total_benefit_received=total_benefit,
        missed_benefit_amount=missed_total,
        card_diagnostics=[CardDiagnostic(**d) for d in diagnostics],
        missed_cases=[MissedCase(**m) for m in top_missed],
        ai_strategy_summary=strategy_summary,
        bm_recommended_card=bm_rec,
    )
