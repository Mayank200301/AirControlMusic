"""
Air Control - Minimal Clean UI Version
Left pinch  -> Frequency
Right pinch -> Speed
Hand gap    -> Volume (no visual shown)
"""

import cv2
import mediapipe as mp
import numpy as np

class TwoHandGesture:

    def __init__(self, smoothing=0.75):
        self.mp = mp.solutions.hands
        self.hands = self.mp.Hands(
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.smoothing = smoothing
        self.last={"freq":700,"speed":1.0,"vol":0.6}

    def smooth(self,k,v):
        self.last[k] = self.last[k]*self.smoothing + v*(1-self.smoothing)
        return self.last[k]

    def pinch(self,hand,w,h):
        try:
            t=hand.landmark[4]  # thumb tip
            i=hand.landmark[8]  # index tip
            x1,y1=int(t.x*w),int(t.y*h)
            x2,y2=int(i.x*w),int(i.y*h)
            d=np.hypot(x2-x1,y2-y1)
            return d,(x1,y1),(x2,y2)
        except:
            return None,None,None

    def process(self,frame):
        h,w,_=frame.shape
        r=self.hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))

        # No hands -> mute output in main
        if not r.multi_hand_landmarks or len(r.multi_hand_landmarks)<2:
            return frame,None

        # Detect Left/Right
        hands=sorted(r.multi_hand_landmarks,key=lambda H:H.landmark[9].x)
        LEFT,RIGHT=hands[:2]

        # FREQ (Left Fingers)
        Ldist,(lx1,ly1),(lx2,ly2)=self.pinch(LEFT,w,h)
        if Ldist is None:return frame,None
        freq=np.interp(Ldist,[20,210],[200,1800])

        # SPEED (Right Fingers)
        Rdist,(rx1,ry1),(rx2,ry2)=self.pinch(RIGHT,w,h)
        if Rdist is None:return frame,None
        speed=np.interp(Rdist,[20,210],[0.5,2.7])

        # VOLUME (Hand Distance)
        Lcx=int(LEFT.landmark[9].x*w)
        Rcx=int(RIGHT.landmark[9].x*w)
        spacing=abs(Rcx-Lcx)
        vol=np.interp(spacing,[50,w],[0,1])

        # Smooth apply
        freq=self.smooth("freq",freq)
        speed=self.smooth("speed",speed)
        vol=self.smooth("vol",vol)

        # ========== UI: ONLY MARKERS + MINI TEXT ==========
        WHITE=(255,255,255)

        cv2.circle(frame,(lx1,ly1),10,WHITE,2)
        cv2.circle(frame,(lx2,ly2),10,WHITE,2)
        cv2.circle(frame,(rx1,ry1),10,WHITE,2)
        cv2.circle(frame,(rx2,ry2),10,WHITE,2)

        cv2.putText(frame,f"{int(freq)}Hz",(lx2+10,ly2-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,WHITE,2)
        cv2.putText(frame,f"{speed:.2f}x",(rx2+10,ry2-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,WHITE,2)

        return frame,{"freq":freq,"speed":speed,"vol":vol}
