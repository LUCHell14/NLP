# Practical 1(b): Convert text to speech
# Install: py -m pip install gTTS playsound==1.2.2
from gtts import gTTS
from playsound import playsound

text = "Welcome to Natural Language Processing"
audio = gTTS(text=text, lang="en", slow=False)
audio.save("myfile.mp3")
print("Audio saved as myfile.mp3")
playsound("myfile.mp3")
