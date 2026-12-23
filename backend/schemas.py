"""
=============================================================================
schemas.py — Pydantic request/response models for FastAPI
=============================================================================
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, field_validator

# Single source for the limit (audit BE-06): MAX_COMMENTS, lowered to PUBLIC_MAX_COMMENTS
# when that is set (config.COMMENT_LIMIT). /api/health reports it as max_comments.
from src.config import COMMENT_LIMIT as MAX_COMMENTS

MODEL_CHOICES = ('auto', 'muril', 'minilm')  # = predictor.MODES
# Accepted before the app became transformer-only; now rejected with a clear message.
RETIRED_MODEL_CHOICES = ('transformer', 'ensemble', 'ml', 'dl')  # = predictor.RETIRED_MODES


# ── Request ────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url: str
    max_comments: int = 1000
    # 'auto' = 'muril' = the main model (ONNX_MODEL, MuRIL v4 by default);
    # 'minilm' = the faster MiniLM model. If it cannot run, the answer is 503.
    model: str = 'auto'
    # 'relevance' = top comments (YouTube caps these at roughly 1,200),
    # 'time' = latest comments. None = the server default (config.COMMENT_ORDER).
    order: Optional[str] = None

    @field_validator('max_comments')
    @classmethod
    def clamp_comments(cls, v):
        return max(10, min(v, MAX_COMMENTS))

    @field_validator('model')
    @classmethod
    def validate_model(cls, v):
        if v in RETIRED_MODEL_CHOICES:
            raise ValueError(
                f"model '{v}' is no longer available: the old ML and BiLSTM models are not served. "
                f"Use one of: {', '.join(MODEL_CHOICES)}"
            )
        if v not in MODEL_CHOICES:
            raise ValueError(f"model must be one of: {', '.join(MODEL_CHOICES)}")
        return v

    @field_validator('order')
    @classmethod
    def validate_order(cls, v):
        if v is not None and v not in ('relevance', 'time'):
            raise ValueError("order must be 'relevance' or 'time'")
        return v


# ── Response ───────────────────────────────────────────────────────────────
class SentimentDistribution(BaseModel):
    positive: float
    negative: float
    neutral: float


class AnalyzeResponse(BaseModel):
    success: bool
    video_id: str
    video_title: str
    channel: str
    thumbnail: str
    total_comments_video: int
    fetched_count: int  # comments received from the YouTube API
    analyzed_count: int  # comments actually classified
    skipped: Dict[str, int]  # reason -> count; not classified
    overall_sentiment: str  # plurality label
    verdict_strength: str  # 'clear' | 'lean' | 'split' (margin between top two labels)
    net_score: float  # (positive - negative) / analysed, in [-1, 1]
    agreement: float  # share of analysed comments in the plurality label
    margin_pp: float  # plurality share minus runner-up share, in percentage points
    mean_model_confidence: float  # mean of each comment's top class probability (uncalibrated)
    distribution: SentimentDistribution
    top_positive: List[str]
    top_negative: List[str]
    processing_time_s: float
    model_used: str  # 'transformer:<folder that ran>', e.g. transformer:muril_v4; 'demo' for /api/demo
    model_label: Optional[str] = None  # display name of model_used, e.g. 'MuRIL v4', 'MiniLM'
    comment_order: str = 'relevance'
    is_demo: bool = False  # True when comments are canned demo data
    partial: bool = False  # fewer comments than requested although the video has more
    stop_reason: str = (
        'all_fetched'  # max_reached | all_fetched | relevance_exhausted | fetch_timeout | consumer_timeout | demo
    )
    stop_message: Optional[str] = None  # plain-language explanation when partial
    # Per-comment results: GET /api/jobs/{job_id}/comments (paginated).
    job_id: Optional[str] = None


# ── Jobs (progress over Server-Sent Events) ─────────────────────────────────
class JobCreated(BaseModel):
    success: bool = True
    job_id: str
    events_url: str  # text/event-stream: started, fetched, classified, done | failed | cancelled
    comments_url: str


class CommentItem(BaseModel):
    index: int  # position in the analysed sample (fetch order)
    text: str
    likes: int
    published: str  # ISO 8601 from YouTube; '' for demo comments
    label: str  # negative | neutral | positive
    confidence: float  # top class probability (uncalibrated)
    scores: Dict[str, float]
    # APPROXIMATE language tag from word lists (lang_markers.guess_language), not a
    # trained detector: on the gold set it matched the human tag for only 46 % of
    # English comments. For filtering and analysis; not shown to users in the UI.
    language_approx: str  # en | ne_rom | ne_en_mix | hi_rom | other | unknown


class CommentsPage(BaseModel):
    success: bool = True
    job_id: str
    total: int  # matching comments (after filters)
    page: int
    page_size: int
    pages: int
    items: List[CommentItem]


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None


class ModelInfo(BaseModel):
    id: str  # request value: 'muril' or 'minilm'
    label: str  # display name, e.g. 'MuRIL v4'
    folder: Optional[str] = None  # model folder under models/stage4/
    loaded: bool  # in memory now (MiniLM loads on its first request)
    available: bool  # can run: loaded, or its files are present and it has not failed to load
    note: Optional[str] = None  # short reason when not available


class HealthResponse(BaseModel):
    status: str  # 'ok' when the main model is loaded, else 'degraded' (analysis returns 503)
    models_loaded: List[str]
    models: List[ModelInfo] = []  # the choices for the request field "model"; MiniLM is not loaded to check
    default_model: Optional[str] = None  # what model='auto' uses now
    transformer_error: Optional[str] = None  # set when the first ONNX_MODEL choice (or all) did not load
    max_comments: Optional[int] = None  # most comments one analysis may ask for (the page's slider maximum)
    analyses_per_hour: Optional[int] = None  # per visitor; None = no limit
    version: str = '1.0.0'
