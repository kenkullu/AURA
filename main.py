import time

from providers.llm import LLMProvider
from core.logger import setup_logger
from audio.voice_controller import VoiceController


def terminal_mode(llm, logger):
    print("\nAURA TEXT MODE")
    print("Commands: /exit, /reset")
    print("--------------------------------")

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
            print("\nAURA: Text mode stopped.")
            break

        except Exception:
            logger.exception("Unexpected error in text mode.")
            print("\nAURA: Something went wrong. Check logs/aura.log.")


def voice_mode(llm, logger):
    controller = VoiceController(llm, logger)

    try:
        controller.start()

        # Keep the main thread responsive to Ctrl+C and ESC.
        while not controller.stop_event.is_set():
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\nAURA: Shutting down voice mode.")

    finally:
        controller.stop()

    print("\nAURA: Voice mode closed.")


def main():
    logger = setup_logger()

    print("\n================================")
    print("       AURA AI ASSISTANT")
    print("================================")
    print("Model: Qwen3.6 35B")
    print("\nChoose a mode:")
    print("1. Text mode")
    print("2. Voice mode")
    print("3. Exit")

    llm = LLMProvider()

    logger.info("AURA started.")

    try:
        while True:
            choice = input("\nSelect (1/2/3): ").strip()

            if choice == "1":
                terminal_mode(llm, logger)

            elif choice == "2":
                voice_mode(llm, logger)

            elif choice == "3":
                print("\nAURA: Goodbye!")
                break

            else:
                print("Invalid choice. Enter 1, 2 or 3.")

    except KeyboardInterrupt:
        print("\n\nAURA: Shutting down.")

    finally:
        logger.info("AURA stopped.")


if __name__ == "__main__":
    main()