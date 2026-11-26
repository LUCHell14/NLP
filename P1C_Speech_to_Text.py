# Practical 1(c): Convert WAV audio to text
# Install: py -m pip install SpeechRecognition
# Keep an audio file named male.wav in the same folder. Internet is required.
import speech_recognition as sr

filename = "male.wav"
recognizer = sr.Recognizer()
with sr.AudioFile(filename) as source:
    audio_data = recognizer.record(source)
try:
    print("Recognized text:")
    print(recognizer.recognize_google(audio_data))
except sr.UnknownValueError:
    print("Could not understand the audio.")
except sr.RequestError as error:
    print("Speech service error:", error)
