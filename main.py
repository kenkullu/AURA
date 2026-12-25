from providers.llm import LLMProvider
from core.logger import setup_logger


def main():
    logger = setup_logger()

    print("\n================================")
    print("       AURA AI ASSISTANT")
    print("================================")
    print("Model: Qwen3.6 35B")
    print("Commands: /exit, /reset")
    print("--------------------------------")

    llm = LLMProvider()

    logger.info("AURA started.")

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/exit":
                print("\nAURA: Goodbye!")
                break

            if user_input.lower() == "/reset":
                llm.reset_conversation()
                print("\nAURA: Conversation cleared.")
                continue

            print("\nAURA: Thinking...")

            response = llm.chat(user_input)

            print(f"\nAURA: {response}")

        except KeyboardInterrupt:
            print("\n\nAURA: Shutting down.")
            break

        except Exception:
            logger.exception("Unexpected error in chat loop.")
            print("\nAURA: Something went wrong. Check logs/aura.log.")

    logger.info("AURA stopped.")


if __name__ == "__main__":
    main()