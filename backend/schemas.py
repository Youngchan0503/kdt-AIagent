from typing import List, Literal, Optional, Tuple
from pydantic import BaseModel, Field
from backend.config import MAX_AMOUNT


# --- 3-1. GET /api/cards ---
class DashboardSummary(BaseModel):
    month: str
    total_spent: int
    total_benefit: int
    picking_rate: float


class CardStatus(BaseModel):
    kind: str
    limit_used: int
    bonus_points: int
    id: str
    name: str
    card_type: Optional[str] = None
    color: str
    image_url: Optional[str] = None
    annual_fee: int
    current_spending: int
    prev_month_spending: int = 0
    spending_basis: str = "전월"
    target_spending: int
    used_discount: int
    max_discount: int
    main_benefits: List[str]


class Reward(BaseModel):
    reward: int
    reward_unit: str


class TransactionItem(Reward):
    id: str
    timestamp: str
    card_id: Optional[str] = None
    card_name: str
    merchant: str
    category: str
    amount: int
    discount: int
    is_performance_counted: bool


class DashboardResponse(BaseModel):
    summary: DashboardSummary
    cards: List[CardStatus]
    recent_transactions: List[TransactionItem]


# --- 3-1-2. GET /api/cards/{id}/transactions ---
class CardTransactionsResponse(BaseModel):
    bonus_points: int = 0
    card_id: str
    card_name: str
    month: str
    counted_total: int
    excluded_total: int
    discount_total: int
    transaction_count: int
    transactions: List[TransactionItem]


# --- 3-2. POST /api/recommend ---
class RecommendRequest(BaseModel):
    merchant: str = Field(..., min_length=1)
    amount: int = Field(..., gt=0, le=MAX_AMOUNT, strict=True)
    preference: Literal["auto", "discount", "point"] = "auto"


class AlternativeCard(Reward):
    card_name: str
    expected_discount: int
    note: str


class AgentTraceItem(BaseModel):
    step: str
    detail: str


class RagSourceItem(BaseModel):
    pdf_id: Optional[str] = None
    application: str = ""
    card_name: str
    page: int
    snippet: str
    summary: Optional[str] = None
    discount_rate: Optional[float] = None
    similarity: float = Field(ge=0, le=1)
    similarity_method: Literal["ko-sbert", "character"]
    highlight_ranges: List[Tuple[int, int]] = Field(default_factory=list)


class RecommendResponse(Reward):
    preference: str = "auto"
    payment_timestamp: str
    merchant: str
    spending_before: int
    period: str
    best_card_id: str
    best_card_name: str
    best_card_color: str
    best_card_image_url: Optional[str] = None
    expected_discount: int
    discount_rate: float
    reason: str
    warnings: List[str]
    remaining_target_after_payment: int
    is_performance_counted: bool = True
    alternatives: List[AlternativeCard]
    agent_trace: List[AgentTraceItem]
    rag_sources: List[RagSourceItem]


# --- 3-3. POST /api/notify ---
class NotifyRequest(BaseModel):
    raw_alert_text: str = Field(..., min_length=1)


class ParsedAlert(Reward):
    benefit_change: int
    card_id: str
    card_name: str
    merchant: str
    category: str
    amount: int
    applied_discount: int
    is_performance_counted: bool
    note: str


class NotifyResponse(BaseModel):
    transaction_id: str
    parsed: ParsedAlert
    updated_dashboard: DashboardResponse


# --- 3-4. GET /api/report/monthly ---
class CardDiagnostic(BaseModel):
    card_name: str
    spent: int
    benefit: int
    annual_fee: int
    picking_rate: float
    status: Literal["본전 달성", "실적 주의", "해지·교체 검토"]
    comment: str


class MissedCase(BaseModel):
    date: str
    merchant: str
    amount: int
    used_card: str
    better_card: str
    missed_amount: int


class BmRecommendedCard(BaseModel):
    card_name: str
    expected_extra_yearly_benefit: int
    reason: str


class MonthlyReportResponse(BaseModel):
    month: str
    total_spent: int
    total_benefit_received: int
    missed_benefit_amount: int
    card_diagnostics: List[CardDiagnostic]
    missed_cases: List[MissedCase]
    ai_strategy_summary: str
    bm_recommended_card: BmRecommendedCard


# --- 3-5 ~ 3-8. PDF & Reset ---
class PdfUploadResponse(BaseModel):
    card_id: str
    card_name: str
    filename: str
    uploaded_at: str
    extracted_tags: List[str]


class UrlUploadRequest(BaseModel):
    url: str = Field(..., min_length=8)


class PdfListItem(BaseModel):
    id: str
    card_id: Optional[str] = None
    card_name: str
    issuer: Optional[str] = None
    color: Optional[str] = None
    image_url: Optional[str] = None
    annual_fee: Optional[int] = None
    filename: str
    uploaded_at: str
    extracted_tags: List[str]
    chunks: Optional[int] = None


class DeletePdfResponse(BaseModel):
    ok: bool = True
    id: str


class ResetDemoResponse(BaseModel):
    ok: bool = True


class AddUserCardRequest(BaseModel):
    card_name: Optional[str] = None
    pdf_id: Optional[str] = None


class AddUserCardResponse(BaseModel):
    id: str
    pdf_id: Optional[str] = None
    name: str
    has_pdf: bool


class DeleteCardResponse(BaseModel):
    ok: bool = True
    id: str


# --- Internal LLM Structured Output schemas ---
class ExtractedCategoryRule(BaseModel):
    category: Literal[
        "카페", "배달", "편의점", "세금", "공과금", "통신", "교통", "쇼핑", "마트", "주유", "구독", "보험", "학습지", "영화", "기타"
    ] = Field(description="혜택이 적용되는 업종")
    benefit_type: Literal["할인", "적립", "캐시백"] = Field(
        default="할인",
        description="혜택 유형: 청구/결제일 할인이면 '할인', 포인트/머니 적립이면 '적립', 현금 캐시백이면 '캐시백'",
    )
    rate: float = Field(default=0.0, ge=0, le=100, description="할인율 또는 적립률 (%). 정액 혜택이면 0.0")
    fixed_amount: int = Field(default=0, ge=0, description="정액 혜택 금액 (예: 스트리밍 1,500원 할인이면 1500). 비율 혜택이면 0")
    min_amount: int = Field(default=0, ge=0, description="건당 최소 결제 금액 (원). 없으면 0")
    only_merchants: List[str] = Field(
        default_factory=list,
        description="특정 가맹점에만 한정된 경우 가맹점명 리스트 (예: ['스타벅스']). 업종 전체면 빈 리스트",
    )
    monthly_cap: Optional[int] = Field(
        default=None, description="해당 업종별 월 최대 할인/적립 한도 (원/포인트). 별도 한도 없으면 null"
    )
    is_performance_counted: bool = Field(
        default=True, description="이 혜택을 받은 결제 건이 전월/당월 실적에 포함되면 true, 제외되면 false"
    )


class LLMExtractedCardProfile(BaseModel):
    card_name: str = Field(description="카드 상품명 (예: 신한카드 Mr.Life)")
    issuer: str = Field(
        description="카드사 짧은 이름 (예: 신한, 현대, 삼성, KB국민, 롯데, 우리, 하나, NH농협, BC, 카카오, 토스)"
    )
    card_type: str = Field(default="보유 카드", description="카드 특징 한 줄 라벨 (8자 내외, 예: 생활비 할인)")
    benefit_type: Literal["할인", "적립", "캐시백"] = Field(
        default="할인", description="카드의 대표 혜택 방식 ('할인', '적립', '캐시백')"
    )
    reward_unit: str = Field(
        default="원 할인",
        description="혜택 표시 단위 (예: '원 할인', 'M포인트', '페이북 머니', '하나머니', '원 캐시백', '포인트')",
    )
    point_to_won_ratio: float = Field(
        default=1.0,
        gt=0,
        le=2.0,
        description="1포인트당 원화 가치 (일반 할인/캐시백/1:1 포인트는 1.0, 현대카드 M포인트 H-Coin 300M=200원은 0.6667)",
    )
    annual_fee: int = Field(default=15000, ge=0, description="국내전용 기준 연회비 (원 단위 정수)")
    target_spending: int = Field(
        default=300000, ge=0, description="혜택 적용을 위한 최소 실적 기준 (원 단위 정수, 예: 300000)"
    )
    spending_basis: Literal["전월", "당월", "주간"] = Field(
        default="전월", description="실적 기준 기간 ('전월', '당월', 또는 '주간')"
    )
    max_discount: int = Field(
        default=20000, ge=0, description="월 통합 할인/적립 한도 (원 단위 정수, 예: 20000)"
    )
    main_benefits: List[str] = Field(
        description="핵심 혜택 태그 3~5개, 각 10자 내외 (예: '카페 10%', '편의점 10%', '전월실적 30만')"
    )
    benefit_excluded_categories: List[str] = Field(
        default_factory=lambda: ["세금", "상품권", "무이자할부", "연회비", "수수료", "이자"],
        description="할인·적립 혜택에서 제외되는 업종/항목 리스트 (예: ['세금', '공과금', '상품권', '무이자할부'])",
    )
    perf_excluded_categories: List[str] = Field(
        default_factory=lambda: ["세금"],
        description="전월/당월 이용실적 산정에서 제외되는 업종/항목 리스트 (약관의 '이용실적 제외' 또는 '이용금액 합산 제외' 기준만 정확히 추출; 적립 제외와 다를 수 있음)",
    )
    category_rules: List[ExtractedCategoryRule] = Field(
        default_factory=list,
        description="약관에 명시된 업종별 할인/적립/캐시백 규칙 목록",
    )


class StrategyChoice(BaseModel):
    card_index: int = Field(ge=0, description="가장 유용한 시연 안내 문구의 번호")


class LLMSourceSummaries(BaseModel):
    source_summaries: List[str] = Field(
        default_factory=list,
        description="각 약관 근거 항목에 대한 한국어 3~4문장 자연어 요약 목록 (입력 순서·개수 일치)",
    )


class AgentCardAdjustment(BaseModel):
    card_name: str = Field(description="카드명 (입력된 카드명과 정확히 일치)")
    reward: int = Field(ge=0, description="calculate_benefit 툴이 계산한 최종 혜택 (포인트 또는 원)")
    expected_discount: int = Field(ge=0, description="calculate_benefit 툴이 계산한 원화 환산 혜택 (원)")
    is_performance_counted: bool = Field(default=True, description="이번 결제의 실적 인정 여부")
    note: str = Field(description="적용 조건 및 1회/월 한도 반영 사유 한 줄 요약")
    summary: str = Field(description="약관 근거 요약 (한국어 3~4문장, 1회/월 한도와 실적 반영 여부 반드시 포함)")


class AgentEvaluationResult(BaseModel):
    card_adjustments: List[AgentCardAdjustment] = Field(
        default_factory=list,
        description="약관 원문을 검토하고 calculate_benefit으로 정밀 계산한 카드별 최종 결과 목록",
    )
