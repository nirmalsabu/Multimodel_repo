import torch
from transformers import LLMTokenizer, LLMModel
import random
# Initialize the tokenizer and model
tokenizer = LLMTokenizer.from_pretrained("llama3.2")
model = LLMModel.from_pretrained("llama3.2")

def get_response(prompt):
# Preprocess the input prompt\n
    inputs = tokenizer(prompt, return_tensors="pt", max_length=50)
    # Get the response from the model
    outputs = model(**inputs)
    response = torch.argmax(outputs.last_hidden_state[:, 0, :])
    response_text = tokenizer.decode(response, skip_special_tokens=True)
    return response_text
def conversational_simulator():
    user_input = input("User: ")
    user_response = get_response(user_input)
    print("Simulator:", user_response)
    # Simulate a conversation
    while True:
        user_input = input(f"User: {user_input}")
        user_response = get_response(user_input)
        print("Simulator:", user_response)
        # Check if the conversation should end
        if "bye" in user_input.lower() or "quit" in user_input.lower():
            break
conversational_simulator()