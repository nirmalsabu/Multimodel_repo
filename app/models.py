from pydantic import BaseModel, Field



class ChatRequest(BaseModel):
    message: str=Field(..., min_length=1, max_length=1000)

class ImageRequest(BaseModel):
    prompt: str
    session_id: str = "default"
    seed: int | None = None