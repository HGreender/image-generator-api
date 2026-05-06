from pydantic import BaseModel, Field
from typing import Optional

class GenerationRequest(BaseModel):
	prompt: str = Field(..., description="Текстовый запрос для генерации")
	seed: Optional[int] = Field(42, description="Seed для воспроизводимости")
	steps: int = Field(50, ge=1, le=100, description="Количество шагов диффузии")
	guidance_scale: float = Field(3.5, ge=1.0, le=10.0)
