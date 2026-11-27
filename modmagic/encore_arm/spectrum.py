"""Full-width Encore analyzer, shared by the Studio and cartridge compiler."""
import numpy as np

ROWS,ROW_LINES,WINDOW=14,14,64
BINS=(1,2,3,4,6,8,11,15,20,26)
COEFFICIENTS=tuple(round(8192*np.cos(2*np.pi*k/WINDOW)) for k in BINS)
POWER_SHIFT=5
LEVELS=np.rint(ROWS*np.log1p(np.sqrt(np.arange(256)))/np.log(17)).astype(np.uint8)
# Two bass bars flank column 20. The opposite halves use independent PF
# bytes so even the center gap is exactly one cell on the 40-cell screen.
COLUMNS=tuple((19-2*b,21+2*b) for b in range(len(BINS)))

def inks(colors,phase):
    return [colors[(phase+(ROWS-1-row)*len(colors)//ROWS)%len(colors)] for row in range(ROWS)]

def levels(samples):
    a=np.zeros(len(BINS),dtype=np.int64)
    b=a.copy()
    coef=np.asarray(COEFFICIENTS)
    for sample in samples:
        a,b=int(sample)+((coef*a+2048)>>12)-b,a
    power=a*a+b*b-((coef*a+2048)>>12)*b
    return LEVELS[np.clip(power>>POWER_SHIFT,0,255)]

def preview(signal,field,colors,rotate,background):
    from ..audio import FPS
    from ..visual_render import RATE
    # The preceding four-field period supplies one shared 64-sample window.
    start=max(0,(field-1)*4)/FPS
    indices=np.rint((start+(20+np.arange(WINDOW))/(FPS*131))*RATE).astype(int)%signal.shape[1]
    measured=levels(np.clip(np.floor(16*signal[:,indices].mean(axis=0)),-16,14))
    phase=max(0,field-1)//5 if rotate else 0
    palette=np.asarray(inks(colors,phase),dtype=np.uint8)
    screen=np.full((ROWS,40),background,np.uint8)
    for height,(left,right) in zip(measured,COLUMNS):
        first=ROWS-int(height)
        screen[first:,left]=screen[first:,right]=palette[first:]
    return screen.repeat(ROW_LINES,axis=0)[:192].repeat(4,axis=1)
