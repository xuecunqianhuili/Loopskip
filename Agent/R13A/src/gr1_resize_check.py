"""CPU interpolation test. No policy or environment is instantiated."""
import cv2, numpy as np, hashlib
from robocasa.utils.gym_utils.gymnasium_groot import GrootRoboCasaEnv
from resources import OUT, atomic
grid = np.random.default_rng(0).integers(0,256,size=(800,1280,3),dtype=np.uint8)
def transform(mode):
    crop=grid[310:770,110:1130]
    first=cv2.resize(crop,(720,480),interpolation=mode)
    return cv2.resize(np.pad(first,((120,120),(0,0),(0,0))),(256,256),interpolation=mode)
hashes = {k:hashlib.sha256(img.tobytes()).hexdigest() for k,img in (
    ('official',GrootRoboCasaEnv.process_img_cotrain(grid)),
    ('linear',transform(cv2.INTER_LINEAR)),('area',transform(cv2.INTER_AREA)))}
print(hashes)
atomic(OUT/'checks/gr1_opencv.json',dict(opencv=cv2.__version__,sha256=hashes,scope='CPU synthetic interpolation unit test only'))
