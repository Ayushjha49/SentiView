"""
=============================================================================
schemas.py — Pydantic request/response models for FastAPI
=============================================================================
"""

from pydantic import BaseModel, field_validator
from typing import Dict, List, Optional

from src.config import MAX_COMMENTS   # single source for the limit (audit BE-06)


# ── Request ────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url        : str
    max_comments: int = 1000
    model      : str  = 'ensemble'   # 'ml', 'dl', 'ensemble'
    # 'relevance' = top comments (YouTube caps these at roughly 1,200),
    # 'time' = latest comments. None = the server default (config.COMMENT_ORDER).
    order      : Optional[str] = None

    @field_validator('max_comments')
    @classmethod
    def clamp_comments(cls, v):
        return max(10, min(v, MAX_COMMENTS))

    @field_validator('model')
    @classmethod
    def validate_model(cls, v):
        if v not in ('ml', 'dl', 'ensemble'):
            raise ValueError("model must be 'ml', 'dl', or 'ensemble'")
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
    neutral : float


class AnalyzeResponse(BaseModel):
    success              : bool
    video_id             : str
    video_title          : str
    channel              : str
    thumbnail            : str
    total_comments_video : int
    fetched_count        : int              # comments received from the YouTube API
    analyzed_count       : int              # comments actually classified
    skipped              : Dict[str, int]   # reason -> count; not classified
    overall_sentiment    : str              # plurality label
    verdict_strength     : str              # 'clear' | 'lean' | 'split' (margin between top two labels)
    net_score            : float            # (positive - negative) / analysed, in [-1, 1]
    agreement            : float            # share of analysed comments in the plurality label
    margin_pp            : float            # plurality share minus runner-up share, in percentage points
    mean_model_confidence: float            # mean of each comment's top class probability (uncalibrated)
    distribution         : SentimentDistribution
    top_positive         : List[str]
    top_negative         : List[str]
    processing_time_s    : float
    model_used           : str
    comment_order        : str  = 'relevance'
    is_demo              : bool = False      # True when comments are canned demo data
    partial              : bool = False      # fewer comments than requested although the video has more
    stop_reason          : str  = 'all_fetched'  # max_reached | all_fetched | relevance_exhausted | fetch_timeout | consumer_timeout | demo
    stop_message         : Optional[str] = None  # plain-language explanation when partial
    ml_model_version     : Optional[str] = None


class ErrorResponse(BaseModel):
    success: bool = False
    error  : str
    detail : Optional[str] = None


class HealthResponse(BaseModel):
    status          : str
    models_loaded   : List[str]
    ml_model_version: Optional[str] = None
    version         : str = '1.0.0'
