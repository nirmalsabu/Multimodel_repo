TOXIC_WORDS = ["hate", "kill", "terror"]

def moderate_output(text: str):
    for word in TOXIC_WORDS:
        if word in text.lower():
            return "Response blocked due to unsafe content."
    return text