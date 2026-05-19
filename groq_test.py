from groq import Groq

client = Groq(api_key="GROQ_API_KEY")
print("🤖 AI Chatbot - type 'quit' to exit")
print("-" * 40)

# Store conversation history
messages = []

# Track total tokens
total_input_tokens = 0
total_output_tokens = 0
total_tokens_used = 0

while True:
    # Get user input
    user_input = input("You: ")

    # Exit if quit
    if user_input.lower() == "quit":
        print("\n=============================")
        print("📊 FINAL TOKEN SUMMARY")
        print("=============================")
        print(f"Total Input tokens:  {total_input_tokens}")
        print(f"Total Output tokens: {total_output_tokens}")
        print(f"Total tokens used:   {total_tokens_used}")
        print("=============================")
        print("Goodbye! 👋")
        break

    # Add to history
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Call AI
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )

    # Get AI response
    ai_response = response.choices[0].message.content

    # Add AI response to history
    messages.append({
        "role": "assistant",
        "content": ai_response
    })

    # ✅ Get token usage
    input_tokens  = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    total_tokens  = response.usage.total_tokens

    # ✅ Add to total
    total_input_tokens  += input_tokens
    total_output_tokens += output_tokens
    total_tokens_used   += total_tokens

    # ✅ Print AI response
    print(f"\n🤖 AI: {ai_response}")
    print("-" * 40)

    # ✅ Print token usage after every conversation
    print(f"📊 Token Usage This Message:")
    print(f"   Input:  {input_tokens}")
    print(f"   Output: {output_tokens}")
    print(f"   Total:  {total_tokens}")
    print(f"📊 Token Usage So Far:")
    print(f"   Input:  {total_input_tokens}")
    print(f"   Output: {total_output_tokens}")
    print(f"   Total:  {total_tokens_used}")
    print("-" * 40)