from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer
from app.Auth import verify_token, create_token
from app.prompt_guard import sanitize_prompt
from app.llm import generate_response
from app.moderation import moderate_output
from app.diffusion import generate_image
from app.models import ChatRequest, ImageRequest

app = FastAPI()
security = HTTPBearer()

@app.post("/login")
def login(username: str):
    token = create_token(username)
    return {"token": token}

@app.post("/chat")
def chat(request: ChatRequest, token=Depends(security)):
    if token is None:
        raise HTTPException(status_code=401, detail="Authorization header missing")
    try:
        username=verify_token(token.credentials)
        clean_prompt = sanitize_prompt(request.message)
        response = generate_response(clean_prompt,username)
        response_text = response.content if hasattr(response, "content") else str(response)
        safe_response = moderate_output(response_text)
        return {"response": safe_response}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/generate-image")
def image(request: ImageRequest, token=Depends(security)):
    try:
        verify_token(token.credentials)
        path = generate_image(request.prompt)
        return {"image_path": path}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
