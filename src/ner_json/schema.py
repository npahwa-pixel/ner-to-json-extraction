from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

EntityType = Literal["PER", "ORG", "LOC", "MISC"]


class Entity(BaseModel):
    type: EntityType
    value: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @field_validator("end")
    @classmethod
    def end_must_be_ge_start(cls, v: int, info):
        start = info.data.get("start", 0)
        if v < start:
            raise ValueError("end must be >= start")
        return v


class ExtractionOutput(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


def schema_dict() -> Dict[str, Any]:
    return ExtractionOutput.model_json_schema()


def validate_extraction(payload: Dict[str, Any]) -> Optional[ExtractionOutput]:
    try:
        return ExtractionOutput.model_validate(payload)
    except ValidationError:
        return None
