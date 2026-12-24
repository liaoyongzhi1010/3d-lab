# Replay subset from depth34_eval.py
import cv2
import numpy as np
def ssim(a,b,m):
    # Local luminance SSIM, evaluated at target foreground pixels (11x11 neighbourhood).
    blur=lambda u:cv2.GaussianBlur(u,(11,11),1.5)
    x,y=[cv2.cvtColor(x.astype('f'),cv2.COLOR_RGB2GRAY)/255 for x in (a,b)]
    p,q=blur(x),blur(y)
    s=((2*p*q+.01**2)*(2*(blur(x*y)-p*q)+.03**2))/((p*p+q*q+.01**2)*(blur(x*x)+blur(y*y)-p*p-q*q+.03**2))
    return float(s[m].mean())
