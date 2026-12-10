"""
=============================================================================
schemas.py — Pydantic request/response models for FastAPI
=============================================================================
"""

from pydantic import BaseModel, validator
from typing import Dict, List, Optional


# ── Request ────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url        : str
    max_comments: int = 1000
    model      : str  = 'ensemble'   # 'ml', 'dl', 'ensemble'

    @validator('max_comments')
    def clamp_comments(cls, v):
        return max(10, min(v, 20000))

    @validator('model')
    def validate_model(cls, v):
        if v not in ('ml', 'dl', 'ensemble'):
            raise ValueError("model must be 'ml', 'dl', or 'ensemble'")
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


class ErrorResponse(BaseModel):
    success: bool = False
    error  : str
    detail : Optional[str] = None


class HealthResponse(BaseModel):
    status       : str
    models_loaded: List[str]
    version      : str = '1.0.0'
