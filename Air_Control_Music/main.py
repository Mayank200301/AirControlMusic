ṇ"""
main.py — FINAL BUILD
Resizable Window + Gesture HUD + Clean Output
"""

import cv2
import librosa
from gesture import TwoHandGesture
from audio_engine import AudioEngine

def run(audio_file=None):

    g = TwoHandGesture()
    engine = AudioEngine(mode="playback" if audio_file else "synth")

    if audio_file:
        y, sr = librosa.load(audio_file, sr=None, mono=True)
        engine.load_playback(y, sr)

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Air Control Music", cv2.WINDOW_NORMAL)  # flexible window

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame,data = g.process(frame)

        if data:  # Hands detected → play normally
            engine.current_amp = data["vol"]
            engine.speed = data["speed"]
            engine.eq_freq = data["freq"]
        else:      # ❗ No hands → mute song
            engine.current_amp = 0.0


        cv2.imshow("Air Control Music",frame)

        if cv2.waitKey(1)==27: break  # ESC to exit

    cap.release()
    engine.stop()
    cv2.destroyAllWindows()

if __name__=="__main__":
    run(r"D:/Music/song.mp3")      # <--- change song name or just run()
    # run()              # synth mode
