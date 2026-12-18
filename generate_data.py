"""Procedural illustrations for smoke tests, NOT photographs or field data."""
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
from pathlib import Path
LABELS = ('glass','metal','organic','paper','plastic','reject')
def sample(label, seed):
    rng=np.random.default_rng(seed)
    n=128
    bg=rng.integers(165,240,3)
    arr=np.clip(bg+rng.normal(0,8,(n,n,3)),0,255).astype('uint8')
    background=Image.fromarray(arr)
    layer=Image.new('RGBA',(n,n))
    d=ImageDraw.Draw(layer)
    x,y=64+rng.integers(-7,8),64+rng.integers(-7,8)
    w,h=int(rng.integers(33,49)),int(rng.integers(58,84))
    color=lambda base: tuple(int(v) for v in np.clip(np.array(base)+rng.integers(-22,23,3),0,255))
    if label=='glass':
        d.rounded_rectangle((x-w//2,y-h//2+15,x+w//2,y+h//2),radius=8,fill=color((65,135,90)),outline=(25,70,42),width=3)
        d.rectangle((x-9,y-h//2-6,x+9,y-h//2+18),fill=color((55,125,85)))
        d.line((x-w//2+7,y-12,x-w//2+7,y+h//2-9),fill=(175,220,190),width=4)
    elif label=='plastic':
        d.rounded_rectangle((x-w//2,y-h//2+12,x+w//2,y+h//2),radius=9,fill=color((63,151,205)),outline=(35,105,170),width=2)
        d.rectangle((x-10,y-h//2-5,x+10,y-h//2+14),fill=color((35,80,180)))
        for yy in range(y-13,y+h//2-4,9): d.line((x-w//2+4,yy,x+w//2-4,yy),fill=(160,215,240),width=2)
    elif label=='metal':
        d.rectangle((x-w//2,y-h//2+8,x+w//2,y+h//2-7),fill=color((145,152,158)))
        d.ellipse((x-w//2,y-h//2,x+w//2,y-h//2+17),fill=(215,220,223),outline=(90,95,100),width=2)
        d.ellipse((x-w//2,y+h//2-16,x+w//2,y+h//2),fill=(150,155,162))
        d.line((x-8,y-h//2+18,x-8,y+h//2-10),fill=(220,225,230),width=5)
    elif label=='paper':
        d.polygon([(x-34,y-40),(x+28,y-43),(x+35,y+37),(x-30,y+40)],fill=color((238,221,180)),outline=(120,105,80),width=2)
        for yy in range(y-24,y+26,9): d.line((x-22,yy,x+22,yy-2),fill=(100,100,92),width=2)
    elif label=='organic':
        for _ in range(8):
            xx,yy=x+rng.integers(-23,24),y+rng.integers(-28,29)
            d.ellipse((xx-17,yy-13,xx+17,yy+13),fill=color((150,85,38)),outline=color((95,62,30)),width=2)
        d.arc((x-13,y-35,x+24,y+3),0,180,fill=(80,125,43),width=5)
    else:
        pts=[(x+int(np.cos(a)*rng.integers(22,43)),y+int(np.sin(a)*rng.integers(20,43))) for a in np.linspace(0,2*np.pi,13,endpoint=False)]
        d.polygon(pts,fill=color((95,80,110)),outline=(65,57,75),width=3)
        for _ in range(7):
            xx,yy=x+rng.integers(-13,14),y+rng.integers(-13,14)
            d.line((xx,yy,xx+10,yy+15),fill=(180,165,185),width=2)
    layer=layer.rotate(float(rng.uniform(-35,35)),resample=Image.Resampling.BICUBIC)
    background.paste(layer,(0,0),layer)
    return background.filter(ImageFilter.GaussianBlur(float(rng.uniform(0,.7))))
if __name__=='__main__':
    for i,label in enumerate(LABELS):
        p=Path('examples')/f'{label}.png'; p.parent.mkdir(exist_ok=True)
        sample(label,90000+i).save(p)
