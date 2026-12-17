"""Shared camera and competition stepping-stone contract, in metres/radians."""
import math

CAMERA_NAME='front_depth'
CAMERA_POS=(.24,0.,.04)
CAMERA_PITCH_DEG=50.
CAMERA_FOVY=70.
CAMERA_WIDTH=64
CAMERA_HEIGHT=48
DEPTH_NEAR=.05
DEPTH_FAR=3.
VISION_CONTRACT='dog27_stones_depth_v1'


def camera_quat(pitch_deg=CAMERA_PITCH_DEG):
    """MuJoCo camera -Z looks +body-X, tilted down; image up follows +body-Z."""
    a=math.radians(-pitch_deg)/2;c=math.cos(a);s=math.sin(a)
    return (.5*(c-s),.5*(c+s),-.5*(c+s),.5*(s-c))


def stone_layout(difficulty):
    """Six staggered squares; final dimensions match the local RC27 map."""
    d=max(0.,min(1.,float(difficulty)))
    size=.5-.3*d
    height=.02+.08*d
    centres=[(x,y) for y,xs in ((.2,(1.,1.6,2.2)),(-.2,(1.3,1.9,2.5))) for x in xs]
    return centres,size,height

# Channels are newest first; one control step is 20 ms.
DEPTH_HISTORY_LAGS=(0,4,8,12)
