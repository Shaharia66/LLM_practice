import ollama

print("🤖 Ollama Local Chatbot - type 'quit' to exit")
print("💻 Running 100% on your PC!")
print("-" * 40)

messages = []

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        print("Goodbye! 👋")
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = ollama.chat(
        model="llama3.2",
        messages=messages
    )

    ai_response = response["message"]["content"]
    messages.append({
        "role": "assistant",
        "content": ai_response
    })

    print(f"\n🤖 AI: {ai_response}")
    print("-" * 40)

    