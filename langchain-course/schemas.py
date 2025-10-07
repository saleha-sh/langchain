from typing import List

from pydantic import BaseModel, Field


class Source(BaseModel):
  url: str = Field(description="The URL of the source.")


class AgentResponse(BaseModel):
  answer: str = Field(description="The answer.")
  source: List[Source] = Field(
    default_factory=list,description="The source."
  )
