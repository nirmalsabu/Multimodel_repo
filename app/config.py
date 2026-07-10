import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
JWT_SECRET = os.getenv("JWT_SECRET", "supersecret")
MODEL_NAME = "llama3.2"