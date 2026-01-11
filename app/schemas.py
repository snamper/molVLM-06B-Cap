from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class CaptionItem(BaseModel):
    """A single caption item for list-style responses."""

    caption: str


class CaptionData(BaseModel):
    """Payload container that keeps caption and a list of results."""

    model_config = ConfigDict(populate_by_name=True)

    caption: str
    items: List[CaptionItem] = Field(default_factory=list, alias="list")
    stats: Dict[str, Any] = Field(default_factory=dict)


class CaptionBase64Request(BaseModel):
    """Request body for base64 captioning."""

    image_base64: str
    prompt: Optional[str] = None
    max_new_tokens: Optional[int] = None
    lang: Optional[str] = None
    max_image_side: Optional[int] = 768


class SafetyRiskItem(BaseModel):
    """A single safety risk classification result."""

    risk_type: str
    level: Optional[str] = None
    reason: Optional[str] = None
    score: Optional[float] = None


class AnalyzeItem(BaseModel):
    """A single analysis item containing OCR/description/categories/safety."""

    ocr_text: str
    image_description: str
    category_titles: List[str] = Field(default_factory=list)
    safety_risks: List[SafetyRiskItem] = Field(default_factory=list)
    stats: Dict[str, Any] = Field(default_factory=dict)


class AnalyzeData(BaseModel):
    """Payload container with list-style results for analysis responses."""

    model_config = ConfigDict(populate_by_name=True)

    items: List[AnalyzeItem] = Field(default_factory=list, alias="list")


class ApiResponse(BaseModel):
    """Standard API response wrapper."""

    code: int
    message: str
    data: Union[CaptionData, AnalyzeData, Dict[str, Any]]


class OpenAIImageURL(BaseModel):
    """OpenAI-style image_url wrapper."""

    url: str


class OpenAIContentPart(BaseModel):
    """OpenAI-style multi-part content item."""

    type: str
    text: Optional[str] = None
    image_url: Optional[OpenAIImageURL] = None


class OpenAIMessage(BaseModel):
    """OpenAI-style chat message."""

    role: str
    content: Union[str, List[OpenAIContentPart]]


class OpenAIChatCompletionRequest(BaseModel):
    """OpenAI-style /v1/chat/completions request."""

    model: Optional[str] = None
    messages: List[OpenAIMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


class OpenAIChatCompletionChoiceMessage(BaseModel):
    """OpenAI-style assistant message in response."""

    role: str
    content: str


class OpenAIChatCompletionChoice(BaseModel):
    """OpenAI-style choice."""

    index: int
    message: OpenAIChatCompletionChoiceMessage
    finish_reason: str


class OpenAIChatCompletionResponse(BaseModel):
    """OpenAI-style /v1/chat/completions response."""

    id: str
    object: str
    created: int
    model: str
    choices: List[OpenAIChatCompletionChoice]
    usage: Optional[Dict[str, Any]] = None
