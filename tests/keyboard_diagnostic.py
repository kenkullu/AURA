from pynput import keyboard

print("Keyboard test started.")
print("Press F8 to test.")
print("Press ESC to exit.")


def on_press(key):
    print(f"PRESSED: {key}")

    if key == keyboard.Key.f8:
        print("SUCCESS: F8 detected!")


def on_release(key):
    print(f"RELEASED: {key}")

    if key == keyboard.Key.esc:
        print("Test stopped.")
        return False


with keyboard.Listener(
    on_press=on_press,
    on_release=on_release
) as listener:
    listener.join()