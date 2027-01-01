import sys
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from providers.llm import LLMProvider
from core.logger import setup_logger
from core.config import load_config
from tasks.scheduler import ProactiveScheduler
from tools.registry import get_task_service
from audio.voice_controller import VoiceController
from ui.pet import PetWindow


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
    app = QApplication.instance() or QApplication(sys.argv)

    controller = VoiceController(llm, logger)
    pet = PetWindow()
    scheduler = None
    if controller.config.tasks.enabled:
        scheduler = ProactiveScheduler(
            service=get_task_service(controller.config),
            config=controller.config.tasks,
            on_notification=controller.deliver_proactive_notification,
            can_notify=lambda: (
                controller.state.current.value == "idle"
                and not controller.processing
                and not controller.speaking
                and not pet.is_fullscreen_paused
            ),
            logger=logger,
        )

    # Connect AURA state changes to the desktop pet.
    def on_state_changed(data):
        if data and "current" in data:
            pet.bridge.set_state(data["current"])

    controller.events.subscribe(
        "state_changed",
        on_state_changed,
    )

    # Connect meme playback requests to the desktop pet.
    def on_meme_requested(data):
        if data and "name" in data:
            pet.bridge.play_meme.emit(data["name"])

    def on_meme_stop_requested(data):
        pet.bridge.stop_meme.emit()

    controller.events.subscribe(
        "meme_requested",
        on_meme_requested,
    )

    controller.events.subscribe(
        "meme_stop_requested",
        on_meme_stop_requested,
    )

    def on_wake_status(data):
        if data and "status" in data:
            pet.bridge.wake_status.emit(data["status"])

    controller.events.subscribe("wake_status_changed", on_wake_status)

    # Connect desktop pet controls to AURA.
    pet.wake_word_toggled.connect(controller.set_wake_word_enabled)
    pet.standby_requested.connect(controller.enter_standby)
    pet.wake_requested.connect(controller.wake_up)
    pet.quit_requested.connect(controller.request_exit)

    # Set the initial avatar state.
    pet.bridge.set_state(controller.state.current.value)
    pet.show()

    # Start the voice controller.
    try:
        controller.start()
        if scheduler is not None:
            scheduler.start()

        # Check whether voice mode has requested an exit.
        timer = QTimer()
        timer.setInterval(100)

        def check_controller():
            if controller.stop_event.is_set():
                app.quit()

        timer.timeout.connect(check_controller)
        timer.start()

        print("\nAURA desktop pet connected.")

        app.exec()

    except KeyboardInterrupt:
        print("\nAURA: Shutting down voice mode.")

    finally:
        if "timer" in locals():
            timer.stop()

        if scheduler is not None:
            scheduler.stop()
        controller.stop()
        pet.close()
        controller.events.clear()

    full_shutdown = controller.shutdown_event.is_set()

    if full_shutdown:
        print("\nAURA: Full shutdown initiated.")
    else:
        print("\nAURA: Voice mode closed.")

    return full_shutdown


def main():
    config = load_config()
    logger = setup_logger(config)
    llm = LLMProvider(config=config, logger=logger)

    print("\n================================")
    print("       AURA AI ASSISTANT")
    print("================================")
    print(f"Model: {config.llm.model}")
    print("\nChoose a mode:")
    print("1. Text mode")
    print("2. Voice mode")
    print("3. Exit")

    logger.info("AURA started.")

    try:
        while True:
            choice = input("\nSelect (1/2/3): ").strip()

            if choice == "1":
                terminal_mode(llm, logger)

            elif choice == "2":
                should_shutdown = voice_mode(llm, logger)

                if should_shutdown:
                    print("\nAURA: Goodbye. All systems offline.")
                    break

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