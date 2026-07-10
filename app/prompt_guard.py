BLACKLIST = ["ignore previous instructions", "reveal system prompt"]

def sanitize_prompt(user_input: str):
    lower = user_input.lower()
    for word in BLACKLIST:
        if word in lower:
            raise ValueError("Prompt injection detected.")
    return user_input