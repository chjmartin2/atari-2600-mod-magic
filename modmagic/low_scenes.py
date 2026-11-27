"""Lower-rate raster exhibitions. Coordinates describe the left half of a reflected playfield."""
from functools import lru_cache
import numpy as np
from .themes import THEMES
from . import fine_scope, review_playfield

# Entries are ordered by cartridge and DAC rate; each is its own animated composition.
GROUPS={
 ('harmony','1x'):('Solar Sail','Pulse Viaduct','Kinetic Loom','Radio Beacon','Silver Fern','Cloud Organ','Orbit Gate','Glass Harp','Thunder Mesa','Tidal Clock'),
 ('encore-arm','1x'):('Lava Bridges','Gyroscope','Polar Station','Comet Wake','Quartz Cathedral','Afterimage','Turbine Hall','Dune Runner','Blossom Engine','Signal Buoys'),
 ('harmony','0.5x'):('Eclipse Sea','Opal Nautilus','Arc Furnace','Glacier Cavern','Sunken Arcade','Jupiter Storm','Dragonfly Glass','Magnetic Bottle','Lantern Parade','Mirror Falls'),
 ('encore-arm','0.5x'):('Black Hole Lens','Bioluminescent Reef','Neon Monsoon','Clockwork Lotus','Saturn Flyby','Lunar Tramway','Electric Jellyfish','Coronal Flare','Aurora Citadel','Crystal Orrery'),
}
SCENES={name:(target,rate) for (target,rate),names in GROUPS.items() for name in names}
FINE={}
for (target,rate),names in list(GROUPS.items()):
    extra=fine_scope.scene_names(target,rate)
    GROUPS[target,rate]=names+extra
    FINE.update({name:(target,rate) for name in extra})
SCENES.update(FINE)
# Keep the numeric scene IDs used by existing cartridge headers stable.
GROUPS['encore-arm','1x']+= (review_playfield.STACK+' (playfield)',)
SCENES[review_playfield.STACK+' (playfield)']=('encore-arm','1x')
def label(name):
    if name==review_playfield.STACK:return review_playfield.HIRES
    if name.endswith(' (playfield)'):return name.replace(' · Encore 15K (playfield)',' (Playfield) · Encore 15K')
    if name in FINE and name not in review_playfield.MODES and not review_playfield.original_meters(name):
        return name.replace(' · ',' (High Resolution) · ')
    return name

@lru_cache(maxsize=48)
def artwork(name):
    target,rate=SCENES[name]
    rows=48 if rate=='0.5x' else 32
    y,x=np.mgrid[:rows,:20]
    x=(19.5-x)/20
    y=(y+.5)*2/rows-1
    r=np.hypot(x,y)
    a=np.arctan2(y,x)
    sin,cos,abs_=np.sin,np.cos,np.abs
    def line(d,w=.038): return abs_(d)<w
    def bands(d,w=.15): return abs_((d+.5)%1-.5)<w
    def circle(cx,cy,rad,w=.035): return line(np.hypot(x-cx,y-cy)-rad,w)
    frames=[]
    for i in range(16):
        u=i/16
        t=2*np.pi*u
        s,c=sin(t),cos(t)
        if name=='Solar Sail':
            m=(line(x-(.8-y)*(.34+.09*s))&(y<.62))|(bands(y*5-u,.12)&(x<.19)&(y<0))|line(y-.65+.13*cos(5*x+t))
        elif name=='Pulse Viaduct':
            m=(bands(np.hypot((x*3+u)%1-.5,y-.27)*3,.11)&(y>-.2))|line(y+.24+.14*cos(5*x+t))|(circle(.64,-.65,.18))
        elif name=='Kinetic Loom':
            m=bands(x*4+.65*sin(y*4+t))^bands(y*4-.6*sin(x*4-t),.12)
        elif name=='Radio Beacon':
            m=(bands(np.hypot(x,y-.6)*3-u,.10)&(y<.55))|(line(x-(y+.6)*.2)&(y>-.6))|line(y-.8)
        elif name=='Silver Fern':
            stem=.22+.28*sin(y*2)+.08*s
            m=line(x-stem)|((x>stem)&(x-stem<.35*(1-y*y))&bands(y*6-(x-stem)*4-u))
        elif name=='Cloud Organ':
            m=(y>.15+.45*sin(np.floor(x*6)+t))&~bands(x*6,.10)|line(y+.55+.12*sin(6*x+t))
        elif name=='Orbit Gate':
            m=circle(0,0,.66+.09*s)|line(np.hypot(x*(1.4+.4*c),y*.86)-.62)|circle(.58*abs_(s),.52*c,.12)
        elif name=='Glass Harp':
            m=(bands(x*6+.45*sin(y*4+t))&(abs_(y)<.9-.58*x))|line(abs_(y)-(.9-.58*x))
        elif name=='Thunder Mesa':
            m=(y>.2+.24*cos(5*x)+.09*sin(9*x+t))&bands(y*5-u,.19)|line(x-.35-.13*sin(np.floor((y+1)*8)*2+t))&(y<.24)
        elif name=='Tidal Clock':
            m=circle(0,-.25,.60)|(line(x*c+(y+.25)*s)&(np.hypot(x,y+.25)<.54))|((y>.45)&bands(y*6+.45*sin(x*5+t)))
        elif name=='Lava Bridges':
            m=line(y-.5*abs_(sin(4*x+t)))|line(y+.6-.25*abs_(sin(5*x-t)))|((y>.58)&bands(x*3+.6*cos(y*6+t)))
        elif name=='Gyroscope':
            m=circle(0,0,.78)|line(np.hypot(x*1.9,y+.48*x*s)-.75)|line(np.hypot(x,y*2+.6*x*c)-.76)| (r<.14)
        elif name=='Polar Station':
            m=(y>.52-.2*cos(x*3))|((x<.52)&(abs_(y-.18)<.26)&~bands(x*7,.20))|line(y+.52-.18*cos(x*5+t))
        elif name=='Comet Wake':
            m=circle(.45+.23*s,-.37+.15*c,.16)|((x>.16)&bands(y*3+x*4+.6*sin(x*5+t)-u,.12)&(y>-.38))
        elif name=='Quartz Cathedral':
            m=line(abs_(y+.14)+1.2*x-.92)|((y>-.7+x*.7)&bands(x*4+.18*sin(y*6+t)))|circle(0,-.04,.28+.06*s)
        elif name=='Afterimage':
            m=bands(np.maximum(x*1.18,abs_(y)) * 3.5-u+.19*sin(y*5+t),.13)
        elif name=='Turbine Hall':
            m=(r<.78)&(sin(5*a+4*r-t)>.3)|circle(0,0,.86)|((r>.93)&bands(y*4+u))
        elif name=='Dune Runner':
            m=line(y+.25-.20*sin(4*x+t))|line(y-.1-.26*sin(4*x-t))|((y>.18)&bands(x/(y+.9)*5+u))
        elif name=='Blossom Engine':
            m=line(r-.51-.22*cos(5*a+t))|line(r-.27-.12*cos(3*a-t))|circle(0,0,.86,.023)
        elif name=='Signal Buoys':
            water=.38+.12*sin(x*7+t)
            m=line(y-water)|circle(.62,water-.19,.16)|((y>.46)&bands(y*6+sin(x*5-t)))|circle(.6,-.49,.12+.09*s)
        elif name=='Eclipse Sea':
            disk=np.hypot(x,y+.40)<.43
            m=(disk&(np.hypot(x-.2-.10*s,y+.49)>.34))|((y>.08)&bands(y*6+.55*sin(5*x+t)-u,.18))
        elif name=='Opal Nautilus':
            m=(r<.93)&(bands(3.6*r-1.5*a/np.pi-u,.13)|((sin(a*13+2*r-t)>.92)&(r>.32)))|circle(0,0,.93)
        elif name=='Arc Furnace':
            m=(r>.56)&(r<.82)&(cos(a*9+t)>.0)|line(x-.15-.13*sin(11*y+t)-.10*sin(19*y-t))&(abs_(y)<.7)|circle(0,0,.88)
        elif name=='Glacier Cavern':
            m=(y<-.65+.36*abs_(sin(5*x+t)))|(y>.77-.29*abs_(sin(6*x-t)))|line(y-.13*sin(x*6+t))
        elif name=='Sunken Arcade':
            m=(bands(np.hypot((x*2+u)%1-.5,y*.8+.02)*3,.12)&(y<.50))|((y>.51)&bands(x/(y+.5)*7+.32*sin(y*8-t)))
        elif name=='Jupiter Storm':
            vortex=np.hypot((x-.51)*1.6,y-.14)
            m=(bands(y*4+.3*sin(x*5+t)+.35/(vortex+.18)-u,.19)&(r<.98))|circle(.51,.14,.19+.04*s)
        elif name=='Dragonfly Glass':
            m=line(np.hypot((x-.45)*1.6,(abs_(y)-.28)*2+.28*s)-.62)|((abs_(y)<.6)&(x<.7)&bands(4*x+4*abs_(y)+.35*s))|(x<.06)
        elif name=='Magnetic Bottle':
            m=(abs_(y)<.92)&bands(x/(.20+.46*abs_(sin(y*2)))*2+.32*sin(y*5+t))|circle(0,0,.14+.05*c)
        elif name=='Lantern Parade':
            dx=(x*2+u)%1-.5
            m=line(abs_(dx)*1.6+abs_(y+.23)-.5)|((abs_(dx)<.23)&(abs_(y+.23)<.30)&bands(dx*8,.18))|((y>.45)&bands(y*6+x*2-u))
        elif name=='Mirror Falls':
            m=(y<-.06)&(bands(x*5+.38*sin(y*8-t))|line(y+.50-.10*cos(7*x+t)))|((y>=-.06)&bands(y*6+.75*cos(6*x+t)))
        elif name=='Black Hole Lens':
            lens=np.hypot(x,y+.07)
            m=line(lens-.40-.03*s)|((lens>.40)&(lens<.95)&bands(2.9*lens+1.5*a/np.pi-u,.12))|line(y-.16+.12/(x+.12)-.06*s)
        elif name=='Bioluminescent Reef':
            m=((y>.17)&(line(x-.5-.16*sin(6*y+t))|bands(3*x+3*y+.36*sin(y*8+t),.10)))|circle(.4,-.52+.13*s,.12)|circle(.74,-.23+.17*c,.08)
        elif name=='Neon Monsoon':
            m=((y<.27)&bands(6*x-2*y+.35*s,.10)&bands(y*4-u+x*2,.27))|((y>.28)&bands(np.hypot(x-.44,(y-.62)*2)*4-u))
        elif name=='Clockwork Lotus':
            m=line(r-.64-.17*cos(6*a+t))|line(r-.39-.15*cos(4*a-t))|((r<.22)&(cos(5*a+t)>.0))|circle(0,0,.93,.022)
        elif name=='Saturn Flyby':
            planet=np.hypot(x,y+.14)<.52
            m=(planet&bands(y*5+.23*sin(x*4+t),.30))|line(np.hypot(x*.89,(y+.04+.18*x)*3.7)-.79-.03*s)|circle(.76,-.6+.07*c,.1)
        elif name=='Lunar Tramway':
            m=((y>-.05)&(line(x-.20-.48*y)|line(x-.33-.65*y)|bands(1.9/(y+.34+1e-4)-u,.09)&(x<.35+.60*y)))|circle(.55,-.57,.19)|line(y+.13-.1*cos(5*x+t))
        elif name=='Electric Jellyfish':
            cap=np.hypot(x*1.20,(y+.08)*1.6)
            m=((y<-.08)&(line(cap-.78-.07*s)|((cap<.78)&bands(4*x+.28*cos(5*y+t)))))|((y>=-.08)&(y<.9-.3*x)&(x<.72)&bands(4*x+.43*sin(8*y-t)))
        elif name=='Coronal Flare':
            m=(r<.41)&bands(y*6+.4*sin(4*x+t),.27)|line(r-.54-.10*sin(7*a+t))|((r>.56)&(r<.90+.06*s)&bands(8*a/np.pi+2*r-u,.12))
        elif name=='Aurora Citadel':
            wall=.22-.21*(np.floor(x*8)%3==0)-.12*cos(4*x)
            m=((y>wall)&(~bands(x*6,.20)|(y>.66)))|((y<-.29)&bands(y*4+.8*sin(4*x+t),.18))
        elif name=='Crystal Orrery':
            m=line(abs_(x)+abs_(y)-.86)|circle(0,0,.57)|circle(.50*abs_(s),.50*c,.13)|line(r-.25-.07*cos(4*a-t))
        frames.append(m)
    return np.asarray(frames,dtype=bool)

def theme_for(name):
    choices=('Desert Sunset','Electric Ice','Aurora','Toxic Lime','Cotton Candy','Arctic Glass','Copper Circuit','Fantasy','Green/Yellow/Red','Rainbow')
    return choices[list(SCENES).index(name)%10]

def foreground_colors(theme):
    colors=THEMES[theme]
    return [colors[(i//3)%len(colors)] for i in range(64)]

def description(name,theme):
    target,rate=SCENES[name]
    if name in review_playfield.MODES or review_playfield.original_meters(name):
        return dict(scene=name,theme=theme,renderer='asymmetric playfield',horizontal_points=40,
                    amplitude_rows=48,visible_scanlines=192,reflect_halves=False)
    if name in FINE:
        return dict(scene=name,theme=theme,renderer='two-field player raster',horizontal_points=96,
                    amplitude_rows=80,visible_scanlines=160,points_per_field=48,reflect_halves=False)
    return dict(scene=name,theme=theme,renderer='music-driven reflected playfield',visible_scanlines=192,
                amplitude_rows=48 if rate=='0.5x' else 32,horizontal_points=20,reflect_halves=True,
                poses=16,lighting_rows=96 if rate=='0.5x' else 32,animated_background=rate=='0.5x')

def preview(recipe,analysis):
    if recipe.mode in review_playfield.MODES or review_playfield.original_meters(recipe.mode):
        return review_playfield.preview(recipe,analysis)
    if recipe.mode in FINE:
        return fine_scope.preview(recipe,analysis)
    from .audio import FPS
    from .visual_render import RGB,RATE
    name=recipe.mode
    target,rate=SCENES[name]
    rows=48 if rate=='0.5x' else 32
    theme=recipe.layers[0].theme if recipe.layers else 'Rainbow'
    field=int(analysis.seconds*FPS)
    fg=foreground_colors(theme)
    # Reconstruct the peak-driven phase at the same row sampling positions.
    fields_per_loop=max(1,round(analysis.audio.shape[1]*FPS/RATE))
    loops,remaining=divmod(field,fields_per_loop)
    start=np.arange(fields_per_loop if loops else remaining)*RATE/FPS
    offsets=(42+np.arange(rows)*(192//rows))*RATE/(262*FPS)
    points=np.rint(start[:,None]+offsets).astype(int)%analysis.audio.shape[1]
    peaks=np.abs(analysis.audio[:,points].mean(axis=0)*8).round().clip(0,8)
    levels=peaks.max(axis=1)
    phase=int(4*(field+1)+3*(loops*levels.sum()+levels[:remaining].sum()))&255
    mask=artwork(name)[phase>>4].repeat(192//rows,0)
    row=np.arange(192)//(192//rows)
    ink=np.array(fg)[(row+(field+1)%256//4)&63]
    if rate=='0.5x':
        glows=np.frombuffer(lighting(name,theme),np.uint8).reshape(3,256)
        index=(row+field+1)&255
        halfband=(np.arange(192)%4==1)|(np.arange(192)%4==2)
        back=glows[np.where(halfband,0,1),index]
        ink=np.where(halfband,glows[2,index],ink)
    else: back=np.zeros(192,np.uint8)
    half=np.where(mask,ink[:,None],back[:,None])
    return RGB[np.concatenate((half,half[:,::-1]),axis=1).repeat(4,1)>>1],f'{name} - {rows} shape rows - audio-driven motion'

@lru_cache(maxsize=64)
def lighting(name,theme):
    """Two background scanline phases and a specular foreground, sampled by the beam."""
    kind=list(SCENES).index(name)%10
    colors=THEMES[theme]
    phase=np.arange(256)*2*np.pi/256
    layers=[]
    for offset in (0,.025):
        p=phase+offset
        light=np.cos((2+kind%3)*p+.9*np.sin(3*p+kind))+.32*np.sin((7+kind)*p)
        hue=np.floor((.5+.5*np.sin(2*p+kind))* (len(colors)-1)).astype(int)
        layers.append(bytes(0 if v<.22 else (colors[k]&0xf0)|(2 if v<.78 else 4) for v,k in zip(light,hue)))
    accent=bytes((colors[int((i//5+kind)%len(colors))]&0xf0) | (12 if i%16<12 else 14) for i in range(256))
    return b''.join(layers)+accent
