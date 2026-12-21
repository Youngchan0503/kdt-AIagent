"""동적 카드 약관 규칙 기반 할인 계산, 업종 분류, 승인 문자 파싱 및 월간 진단."""

import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from backend.config import DEMO_DAY, DEMO_MONTH, MAX_AMOUNT, REPORT_YEAR


def won(n: int) -> str:
    return f"{int(round(n)):,}원"


def has_batchim(word: str) -> bool:
    s = str(word).strip()
    if not s:
        return False
    ch = s[-1]
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        return (code - 0xAC00) % 28 != 0
    if ch in "0136789":
        return True
    return ch.lower() in "lmnr"


def eun_neun(word: str) -> str:
    return f"{word}{'은' if has_batchim(word) else '는'}"


def euro_ro(word: str) -> str:
    s = str(word).strip()
    if not s:
        return word
    ch = s[-1]
    code = ord(ch)
    jong = (code - 0xAC00) % 28 if 0xAC00 <= code <= 0xD7A3 else -1
    suffix = "으로" if (has_batchim(s) and jong != 8) else "로"
    return f"{word}{suffix}"


ISSUER_COLORS: Dict[str, str] = {
    "신한": "#1E40AF",
    "현대": "#111827",
    "삼성": "#0E7490",
    "KB": "#B45309",
    "국민": "#B45309",
    "롯데": "#BE123C",
    "우리": "#0284C7",
    "하나": "#047857",
    "농협": "#15803D",
    "NH": "#15803D",
    "BC": "#B91C1C",
    "카카오": "#CA8A04",
    "토스": "#1D4ED8",
    "기업": "#1E3A8A",
    "IBK": "#1E3A8A",
}

FALLBACK_PALETTE = ["#1E40AF", "#111827", "#0E7490", "#4338CA", "#0F766E", "#9F1239"]


def pick_card_color(issuer: str, card_name: str, index: int = 0) -> str:
    text = f"{issuer} {card_name}".upper()
    for key, hex_color in ISSUER_COLORS.items():
        if key.upper() in text:
            return hex_color
    return FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)]


CATEGORY_KEYWORDS: List[Tuple[str, List[str]]] = [
    ("카페", ["스타벅스", "투썸", "이디야", "메가커피", "빽다방", "폴바셋", "할리스", "블루보틀", "컴포즈", "커피", "카페"]),
    ("배달", ["배달의민족", "배민", "요기요", "쿠팡이츠", "땡겨요"]),
    ("편의점", ["GS25", "CU", "세븐일레븐", "이마트24", "미니스톱", "편의점"]),
    ("세금", ["국세청", "국세", "관세", "지방세", "위택스", "홈택스", "세금"]),
    ("통신", ["SKT", "SK텔레콤", "KT", "LGU+", "LG유플러스", "통신요금", "이동통신", "휴대폰요금"]),
    ("공과금", ["한국전력", "한전", "도시가스", "수도", "관리비", "전기요금", "전기료"]),
    ("교통", ["지하철", "버스", "택시", "티머니", "코레일", "KTX", "SRT", "카카오T"]),
    ("마트", ["이마트", "홈플러스", "롯데마트", "코스트코", "트레이더스", "하나로마트"]),
    ("쇼핑", ["쿠팡", "네이버쇼핑", "11번가", "G마켓", "옥션", "SSG", "무신사", "올리브영", "백화점", "롯데온", "이마트몰", "신세계몰", "지그재그", "W컨셉", "크림", "오늘의집", "컬리", "오아시스", "교보문고", "영풍문고", "예스24"]),
    ("주유", ["GS칼텍스", "SK에너지", "S-OIL", "현대오일뱅크", "주유소"]),
    ("구독", ["넷플릭스", "유튜브", "멜론", "디즈니", "웨이브", "티빙", "스포티파이", "쿠팡와우", "왓챠", "지니뮤직"]),
    ("보험", ["생명보험", "손해보험"]),
    ("학습지", ["학습지"]),
    ("영화", ["CGV", "롯데시네마", "메가박스", "영화관", "영화"]),
]


def categorize_keyword(merchant: str) -> str:
    normalized = re.sub(r"\s+", "", merchant).upper()
    normalized = normalized.replace("아이스크림", "")
    matches = [(len(k), cat) for cat, keys in CATEGORY_KEYWORDS for k in keys if k.upper() in normalized]
    return max(matches, key=lambda match: match[0])[1] if matches else "기타"


class InvalidAlert(ValueError):
    """Do not let an LLM guess a replacement for invalid transaction data."""


def match_card(label: str, cards: List[dict]) -> dict:
    key = "".join(label.split()).casefold()
    for c in cards:
        if key == "".join(c["name"].split()).casefold():
            return c
    key = key.removesuffix("카드")
    matches = [c for c in cards if key and key in {
        c["issuer"].casefold().removesuffix("카드"),
        c["name"].split()[0].casefold().removesuffix("카드"),
    }]
    if len(matches) > 1:
        raise InvalidAlert("같은 카드사의 카드가 여러 장이에요. 대괄호 안에 카드 상품명을 입력해 주세요.")
    if not matches:
        raise ValueError("알림에서 보유 카드를 찾지 못했어요. 카드 상품명을 확인해 주세요.")
    return matches[0]


def alert_timestamp(mm: int, dd: int, hh: int, mi: int) -> str:
    try:
        dt = datetime(REPORT_YEAR, mm, dd, hh, mi)
    except ValueError:
        raise InvalidAlert("승인 날짜와 시간을 확인해 주세요.") from None
    if mm != DEMO_MONTH:
        raise InvalidAlert(f"시연 중에는 {DEMO_MONTH}월 승인 내역만 반영할 수 있어요.")
    return dt.strftime("%Y-%m-%d %H:%M")


def parse_alert_regex(raw_alert_text: str, cards: List[dict]) -> dict:
    if not cards:
        raise InvalidAlert("등록된 카드가 없어요. [내 카드] 탭에서 먼저 카드를 등록해 주세요.")
    text = " ".join(raw_alert_text.split())
    if "승인" not in text or re.search(
        r"취소|거절|환불|실패|예정|미승인|승인불가|(?<!일시)불승인|승인거부|승인요청|승인대기|승인보류|승인오류|승인안됨|승인되지|승인불능|승인불일치|승인전$|승인철회",
        "".join(text.split())
    ):
        raise InvalidAlert("승인 완료된 결제만 등록할 수 있어요.")

    # Only consume the sender prefix. Issuer names can occur in the merchant itself.
    text = re.sub(r"^\[Web발신\]\s*", "", text, flags=re.I)
    header = re.match(r"^\[([^\]]+)\]\s*", text)
    if header:
        try:
            card = match_card(header[1], cards)
        except ValueError as exc:
            raise InvalidAlert(str(exc)) from exc
        text = text[header.end():]
    else:
        names = [c["name"] for c in cards] + [c["issuer"] for c in cards if c["issuer"]]
        pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        prefix = re.match(rf"^({pattern})(?:카드)?(?=\s|승인|\()", text, flags=re.I)
        if not prefix:
            raise ValueError("알림에서 보유 카드를 찾지 못했어요.")
        card = match_card(prefix[1], cards)
        text = text[prefix.end():]

    ref = re.search(r"승인\s*번호\s*[:#]?\s*([a-zA-Z0-9-]+)", text)
    if ref:
        text = text[:ref.start()] + " " + text[ref.end():]
    if "승인" not in text:
        raise InvalidAlert("승인 완료 문구가 필요합니다.")
    text = re.sub(r"(?:누적(?:\s*(?:이용|결제|승인))?|잔액|잔여\s*한도|이용\s*가능\s*한도|결제후잔액|총이용)(?:\s*금액)?\s*[:：]?\s*[\d,]+\s*원", " ", text)
    if re.search(r"누적|잔액|잔여한도|이용가능한도", "".join(text.split())):
        raise InvalidAlert("누적액과 잔액을 제외한 승인 금액만 입력해 주세요.")
    amounts = list(re.finditer(r"[+-]?[\d,.]+\s*원", text))
    if len(amounts) != 1:
        raise InvalidAlert("승인 금액 한 건만 입력해 주세요.")
    amt = amounts[0]
    value = amt[0][:-1].strip()
    if not re.fullmatch(r"\d+|\d{1,3}(?:,\d{3})+", value):
        raise InvalidAlert("승인 금액을 확인해 주세요.")
    amount = int(value.replace(",", ""))
    if not 0 < amount <= MAX_AMOUNT:
        raise InvalidAlert("승인 금액을 확인해 주세요.")
    text = text[:amt.start()] + " " + text[amt.end():]
    dates = list(re.finditer(r"(?<!\d)(?:(\d{2,4})[-./])?(\d{1,2})[-./](\d{1,2})(?![\d.]|L|리터)", text, re.I))
    times = list(re.finditer(r"(?<!\d)(\d{1,2}):(\d{1,2})(?::(\d{2}))?(?![\d:])", text))
    if len(dates) > 1 or len(times) > 1:
        raise InvalidAlert("승인 일시 한 건만 입력해 주세요.")
    mm, dd = DEMO_MONTH, DEMO_DAY
    if dates:
        d = dates[0]
        if d[1] and int(d[1]) not in (REPORT_YEAR, REPORT_YEAR % 100):
            raise InvalidAlert("시연 연도를 확인해 주세요.")
        mm, dd = int(d[2]), int(d[3])
    hh, mi = (int(times[0][1]), int(times[0][2])) if times else (12, 0)
    timestamp = alert_timestamp(mm, dd, hh, mi)
    if times and times[0][3]:
        if int(times[0][3]) >= 60:
            raise InvalidAlert("승인 시간을 확인해 주세요.")
        timestamp += ":" + times[0][3]
    for match in sorted(dates + times, key=lambda m: -m.start()):
        text = text[:match.start()] + " " + text[match.end():]
    if re.search(r"\d\s*[:/년월]|\d{4}[-.]\d", text):
        raise InvalidAlert("승인 날짜와 시간을 확인해 주세요.")
    merchant = re.sub(r"일시불|\d+\s*개월|할부|승인\s*완료|승인|결제금액|이용금액", " ", text)
    merchant = " ".join(merchant.split()).strip(" :,-")
    if not merchant or not re.search(r"[가-힣a-zA-Z]", merchant):
        raise InvalidAlert("가맹점명을 찾지 못했어요.")
    return {"card": card, "amount": amount, "merchant": merchant, "approval_no": ref[1] if ref else "",
            "timestamp": timestamp, "date": timestamp[:10]}


def diagnose_cards(cards: List[dict]) -> List[dict]:
    diagnostics: List[dict] = []
    for c in cards:
        total_spent = c["total_spent"]
        picking = (c["used_discount"] / total_spent) * 100.0 if total_spent > 0 else 0.0
        target = max(1, c["target_spending"])
        gap = max(0, c["target_spending"] - c["current_spending"])
        achieved = c["current_spending"] / target

        if total_spent == 0:
            status = "실적 주의"
            comment = f"이번 달 아직 결제 내역이 없습니다. 전월 실적 기준({won(c['target_spending'])})을 확인해 보세요."
        elif picking < 1.5:
            status = "해지·교체 검토"
            main_b = c["main_benefits"][0] if c["main_benefits"] else "주력 혜택"
            comment = f"혜택률 {picking:.1f}%로 낮습니다. 주력 혜택({main_b}) 활용도를 점검해 보세요."
        elif achieved >= 0.8 and c["used_discount"] * 12 >= c["annual_fee"]:
            status = "본전 달성"
            if gap > 0:
                comment = f"실적 {round(c['target_spending'] / 10000)}만원까지 {won(gap)}만 더 쓰면 다음 달 혜택이 유지됩니다."
            else:
                comment = "이번 달 실적을 달성했습니다. 남은 결제는 다른 카드로 분산하세요."
        else:
            status = "실적 주의"
            comment = f"전월 실적 {round(c['target_spending'] / 10000)}만원까지 {won(gap)} 부족합니다."

        if c.get("kind") == "weekly":
            status = "실적 주의" if gap else "본전 달성"
            comment = f"이번 주 평일 실적 {won(c['current_spending'])} · 주말 캐시백 기준은 5만·10만·20만원입니다."
        elif c.get("kind") == "m" and gap:
            status = "실적 주의"
            comment = f"기본 적립 기준까지 {won(gap)} 남았습니다. M포인트는 H-Coin 교환 기준으로 계산합니다."
        diagnostics.append(
            {
                "card_name": c["name"],
                "spent": int(total_spent),
                "benefit": int(c["used_discount"]),
                "annual_fee": int(c["annual_fee"]),
                "picking_rate": round(picking, 1),
                "status": status,
                "comment": comment,
            }
        )
    return diagnostics


# =====================================================================
# 범용(미검증/신규 업로드 PDF) 카드용 다중 규칙 평가기 + 제외 가드
# =====================================================================

GENERIC_BENEFIT_EXCLUDED_RE = re.compile(
    r"국세|관세|지방세|세금|위택스|홈택스|건강보험|국민연금|고용보험|산재보험|"
    r"과태료|벌금|벌과금|인지세|송달료|카드론|현금서비스|연회비|연체료|수수료|"
    r"대출이자|할부이자|카드이자|연체이자|^이자$|상품권|기프트|선불카드|포인트충전"
)


def floor10(val: float) -> int:
    return int(val // 10) * 10


def normalize_rules_list(rules_obj: dict) -> List[dict]:
    """Support both new list format and legacy dict format for card rules."""
    raw = (rules_obj or {}).get("rules")
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        return [{"category": k, **v} for k, v in raw.items() if isinstance(v, dict)]
    return []


def find_best_rule(rules_obj: dict, merchant: str, category: str) -> Optional[dict]:
    """
    Find the best matching rule for (merchant, category) from a card's rules list.
    Explicitly guards tax/public/fee/prepaid exclusions from falling back to '기타'.
    """
    m_norm = re.sub(r"\s+", "", merchant).upper()
    if category == "세금" or GENERIC_BENEFIT_EXCLUDED_RE.search(m_norm):
        return None

    all_rules = normalize_rules_list(rules_obj)
    if not all_rules:
        return None

    def _matches_only(only_list: List[str]) -> bool:
        return bool(only_list) and any(
            re.sub(r"\s+", "", k).upper() in m_norm for k in only_list if k
        )

    specific_hits = [r for r in all_rules if _matches_only(r.get("only") or [])]
    if specific_hits:
        return max(specific_hits, key=lambda r: float(r.get("rate") or 0.0))

    general_cat_hits = [
        r for r in all_rules
        if r.get("category") == category and not (r.get("only") or [])
    ]
    if general_cat_hits:
        return max(general_cat_hits, key=lambda r: float(r.get("rate") or 0.0))

    fallback_hits = [
        r for r in all_rules
        if r.get("category") == "기타" and not (r.get("only") or [])
    ]
    if fallback_hits:
        return min(fallback_hits, key=lambda r: float(r.get("rate") or 0.0))

    unmatched_only = [
        r for r in all_rules
        if r.get("category") == category and (r.get("only") or [])
    ]
    if unmatched_only:
        return max(unmatched_only, key=lambda r: float(r.get("rate") or 0.0))

    return None


def evaluate_generic_card(
    card: dict,
    merchant: str,
    category: str,
    amount: int,
    history: Dict[str, int],
    prior_spending: Optional[int] = None,
) -> dict:
    """Evaluate an unverified/newly-uploaded PDF card using its extracted rules_json."""
    rules_obj = card.get("rules") or {}
    if not normalize_rules_list(rules_obj):
        return {
            "reward": 0,
            "counted": False,
            "note": "검증된 약관 없음 · 산정 보류",
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    m_compact = re.sub(r"\s+", "", merchant)
    card_btype = str(rules_obj.get("benefit_type") or "할인")
    benefit_excluded: List[str] = rules_obj.get("benefit_excluded") or ["세금"]
    perf_excluded: List[str] = rules_obj.get("perf_excluded") if "perf_excluded" in rules_obj else ["세금"]

    def _is_excluded(excl_list: List[str]) -> bool:
        if category in excl_list:
            return True
        if category == "세금" and any(k in "".join(excl_list) for k in ("세금", "국세", "지방세", "관세")):
            return True
        return any(k and k in m_compact for k in excl_list)

    explicit_rule = find_best_rule(rules_obj, merchant, category)
    is_benefit_excl = _is_excluded(benefit_excluded) or (
        explicit_rule is None and bool(GENERIC_BENEFIT_EXCLUDED_RE.search(m_compact))
    )
    counted = not _is_excluded(perf_excluded)

    basis = str(rules_obj.get("spending_basis") or card.get("spending_basis") or "전월")
    target = int(card.get("target_spending") or 0)
    if basis == "전월" and target > 0 and prior_spending is not None and prior_spending < target:
        return {
            "reward": 0,
            "counted": counted,
            "note": f"전월 실적 미달 ({won(prior_spending)}/{won(target)}) — 이번 달 혜택 제외",
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    if is_benefit_excl:
        note = f"{card_btype} 제외{' · 실적 인정' if counted else ' · 실적 제외'}"
        return {
            "reward": 0,
            "counted": counted,
            "note": note,
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    rule = find_best_rule(rules_obj, merchant, category)
    if not rule or (float(rule.get("rate") or 0.0) <= 0 and int(rule.get("fixed_amount") or 0) <= 0):
        note = f"해당 가맹점 {card_btype} 혜택 없음{' · 실적 인정' if counted else ''}"
        return {
            "reward": 0,
            "counted": counted,
            "note": note,
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    rule_btype = str(rule.get("benefit_type") or card_btype)
    only_list = rule.get("only") or []
    min_amt = int(rule.get("min") or 0)
    sub_cap = rule.get("cap")
    rate = float(rule.get("rate") or 0.0)
    fixed_amt = int(rule.get("fixed_amount") or 0)
    max_disc = int(card.get("max_discount") or 0)
    total_used = int(history.get("_total", 0))
    remaining = max(0, max_disc - total_used) if max_disc > 0 else 10**9

    m_norm = m_compact.upper()
    if only_list and not any(re.sub(r"\s+", "", k).upper() in m_norm for k in only_list if k):
        return {
            "reward": 0,
            "counted": counted,
            "note": f"{'·'.join(only_list)} 한정 혜택 — 대상 가맹점 아님",
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }
    if min_amt > 0 and amount < min_amt:
        return {
            "reward": 0,
            "counted": counted,
            "note": f"건당 {won(min_amt)} 이상 결제 시 적용 (조건 미달)",
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    bucket = f"cat:{category}" if sub_cap is not None else "_total"
    cap = remaining
    if sub_cap is not None:
        cap = min(cap, max(0, int(sub_cap) - int(history.get(bucket, 0))))

    raw = fixed_amt if fixed_amt > 0 else floor10((amount * rate) / 100.0)
    if cap <= 0:
        note = f"이번 달 {category} {rule_btype} 한도 소진" if sub_cap is not None else f"이번 달 통합 {rule_btype} 한도 소진"
        return {
            "reward": 0,
            "counted": counted,
            "note": note,
            "page": 0,
            "anchor": "",
            "bucket": "",
            "used": 0,
        }

    reward_amt = min(raw, cap)
    if rule.get("counted") is False:
        counted = False
    if fixed_amt > 0:
        note = f"정액 {won(reward_amt)} {rule_btype}" if raw <= cap else f"한도 부족으로 {won(reward_amt)}만 {rule_btype}"
    else:
        rate_lbl = int(rate) if rate == int(rate) else rate
        note = f"{rate_lbl}% {rule_btype} 가능" if raw <= cap else f"한도 부족으로 {won(reward_amt)}만 {rule_btype}"
    return {
        "reward": int(reward_amt),
        "counted": counted,
        "note": note,
        "page": 0,
        "anchor": "",
        "bucket": bucket,
        "used": int(reward_amt),
    }

