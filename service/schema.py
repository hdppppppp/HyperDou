from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FULL_DECK = [rank for rank in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]
Card = Annotated[int, Field(strict=True, ge=0, le=30)]
Seat = Literal[0, 1, 2]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Deal(StrictModel):
    first: list[Card] = Field(min_length=17, max_length=17)
    second: list[Card] = Field(min_length=17, max_length=17)
    third: list[Card] = Field(min_length=17, max_length=17)
    bottom: list[Card] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_deck(self):
        if Counter(self.first + self.second + self.third + self.bottom) != Counter(FULL_DECK):
            raise ValueError("deal must contain exactly one valid 54-card deck")
        return self


class HistoricalAction(StrictModel):
    seat: Seat
    action: list[Card] = Field(max_length=20)


class DecisionRequest(StrictModel):
    request_id: str = Field(min_length=1, max_length=128)
    state_version: int = Field(ge=0)
    seat: Seat
    mode: Literal["pure", "bid123", "full"] = "pure"
    deal: Deal
    history: list[HistoricalAction] = Field(default_factory=list, max_length=256)
