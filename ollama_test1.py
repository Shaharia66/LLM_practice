import ollama

# ✅ Simple chat
response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": "Hello! Who are you?"
        }
    ]
)

print(response["message"]["content"])