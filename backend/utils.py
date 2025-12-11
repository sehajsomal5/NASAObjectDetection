import pyttsx3

engine = pyttsx3.init()

def speak(text):
    """
    Speak text aloud.
    """
    engine.say(text)
    engine.runAndWait()
