"""
audio_engine.py — Playback speed + EQ filter (NOW ACTUALLY AFFECTS MP3)
"""

import numpy as np
import sounddevice as sd
import threading
from scipy.signal import butter, lfilter, resample

class AudioEngine:
    def __init__(self, sample_rate=44100, blocksize=1024, mode="playback"):
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.mode = mode   # "playback"
        
        # parameters controlled by gesture
        self.current_amp = 0.5
        self.speed = 1.0
        self.eq_freq = 800  # controlled by left hand
        
        self.buffer = None
        self.pos = 0.0
        
        # EQ Filters
        self.lowpass_b, self.lowpass_a = butter(4, 0.4)    # bass mode
        self.highpass_b, self.highpass_a = butter(4, 0.15, btype='high') # treble mode
        
        self.scope = np.zeros(200,dtype=np.float32)
        self.lock = threading.RLock()
        
        self.stream = sd.OutputStream(
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.blocksize,
            callback=self.callback
        )
        self.stream.start()

    def callback(self,out,frames,info,status):
        with self.lock:
            if self.buffer is None:
                out[:] = np.zeros((frames,1))
                return

            sig = np.zeros(frames,dtype=np.float32)
            
            # SPEED CONTROL (finally ACTIVE)
            for i in range(frames):
                idx = int(self.pos)
                frac = self.pos - idx
                if idx+1 < len(self.buffer):
                    sig[i] = (1-frac)*self.buffer[idx] + frac*self.buffer[idx+1]
                else:
                    sig[i]=0
                    
                self.pos += self.speed
                if self.pos >= len(self.buffer): 
                    self.pos = 0   # loop

            # ---------- EQ controlled by LEFT HAND ----------
            # eq_freq <800 → lowpass/bass
            # eq_freq >800 → high-boost
            if self.eq_freq < 800:
                sig = lfilter(self.lowpass_b,self.lowpass_a,sig)
            else:
                sig = lfilter(self.highpass_b,self.highpass_a,sig)

            # volume
            sig *= self.current_amp
            
            # scope (send to HUD)
            step = max(1,len(sig)//len(self.scope))
            self.scope = sig[::step][:len(self.scope)]

            out[:,0] = sig

    def load_playback(self,y,sr):
        # resample to engine SR
        if sr != self.sample_rate:
            y = resample(y, int(len(y)*(self.sample_rate/sr)))
        y=y.astype(np.float32)
        y=y/np.max(np.abs(y)+1e-9)
        self.buffer=y
    
    def get_scope(self):
        return self.scope.copy()

    def stop(self):
        self.stream.stop();self.stream.close()
