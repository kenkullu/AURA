from providers.llm import LLMProvider


def test_qwen_connection():
    llm = LLMProvider()

    response = llm.chat(
        "Reply with exactly: AURA connection successful"
    )

    assert response.strip() == "AURA connection successful"


def test_conversation_history():
    llm = LLMProvider()

    llm.messages = [
        {"role": "user", "content": "My favourite colour is blue."},
        {"role": "assistant", "content": "Got it, your favourite colour is blue."}
    ]

    assert len(llm.messages) == 2

    llm.reset_conversation()

    assert len(llm.messages) == 0