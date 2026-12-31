from core.logger import setup_logger
from audio.stt import SpeechToText


def main():
    logger = setup_logger()
    stt = SpeechToText(logger)

    print("Loading AURA speech recognition...")
    stt.load_model()

    print("\nSpeak for 5 seconds after the prompt.")
    input("Press ENTER when ready...")

    recognized_text = stt.listen_once(duration=5)

    print("\nAURA recognized:")
    print(recognized_text if recognized_text else "[No speech detected]")


if __name__ == "__main__":
    main()