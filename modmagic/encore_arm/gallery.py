"""Playfield artwork shared by the Encore compiler and the Studio preview."""
from functools import lru_cache
import numpy as np
from . import spectrum
from ..themes import THEMES

# Fixed screen coordinates are cell centers. The TIA reflects the left half
# about the optical center, except for scenes designed as two monitor panels.
SCENES = {
    'Vector Highway': ('Desert Sunset', 'A perspective scope rises with excess signal power. Each bass attack jumps the sky ahead in its palette cycle.'),
    'Gravity Well': ('Rainbow', 'The rings expand and contract with the level of the mix. Bass attacks push them farther outward.'),
    'Aurora Scope': ('Aurora', 'The live mix draws a luminous ribbon above a mountain skyline.'),
    'Reactor Iris': ('Copper Circuit', 'Bass attacks open six curved blades inside a circular reactor housing.'),
    'Peak Console': ('Green/Yellow/Red', 'Four solid frequency bars flank the master level meter and its held peak.'),
    'Prism Peaks': ('Arctic Glass', 'High, middle and low frequency contours travel outward under a star field.'),
    'Neon Rain': ('Electric Ice', 'Musical accents send a sideways gust down the falling rain. Bass hits open the puddles below.'),
    'Pulse Type': ('Fantasy', 'The title scrolls across the center above two fixed lines that cycle through the selected palette.'),
    'Zero Crossing': ('Rainbow', 'A connected master waveform runs between two peak meters that expand outward from the center.'),
    'Echo Vault': ('Skyscape', 'Four mirrored diagonals trace the mixed waveform. Kicks accelerate the tunnel and advance its palette.'),
    'Five Scopes': ('Rainbow', 'Four channel scopes form a two-by-two grid above the full-width master. Filled waveforms meet their own center and disappear at zero.'),
    'Spectrum': ('Green/Yellow/Red', 'Twenty solid bars show ten frequency bands. Bass rises at the center, with treble at the edges.'),
    'Checker Grid': ('City Skyline', 'A perspective checker floor rolls toward the horizon and changes color on bass attacks.'),
}
FRAMES, ROWS = 32, 96
# Wide moving contours require more distinct PF triplets. Sixteen complete
# poses leave room for resident sample sectors on direct-SD players.
COARSE_PHASE = ('Gravity Well','Reactor Iris','Prism Peaks','Echo Vault','Neon Rain')

def pose(scene, phase):
    if scene=="Checker Grid": return (phase//4*4)%FRAMES
    return (phase*2 if scene in COARSE_PHASE else phase) % FRAMES
GAIN = (0,5,10,14,18,22,25,28,31,34,37,40,42,44,45,46,47)
METER_GAIN = (0,3,5,7,8,9,10,11,12,12,13,13,14,14,15,15)
ROTATING = ('Gravity Well','Neon Rain','Vector Highway','Echo Vault','Aurora Scope','Prism Peaks','Peak Console','Reactor Iris','Pulse Type','Checker Grid','Spectrum')
SCOPE = ('Aurora Scope','Zero Crossing')
WINDOW_SCENES = (*SCOPE,'Vector Highway','Five Scopes','Echo Vault')
METER = ('Peak Console',)
WIDE = ('Five Scopes','Pulse Type','Spectrum')
REPEAT = ('Aurora Scope','Zero Crossing')

@lru_cache(maxsize=24)
def artwork(scene, title='PULSE'):
    y, x = np.mgrid[:ROWS,:20]
    u, v = (19.5-x)/20, (y-47.5)/48
    radius=np.sqrt(u*u+v*v)
    stars=((x*83+y*47+x*y*7)%277==1)
    frames=[]
    for f in range(FRAMES):
        t=2*np.pi*f/FRAMES
        if scene=='Vector Highway':
            # Keep other foreground elements clear of the sun's color band.
            sun=(u/.48)**2+((y-22)/17.5)**2<1
            sun &= (y<23)|((y%6)<np.maximum(1,5-(y-23)//5))
            ridge=45-3*np.cos(7*u)-3*np.abs(np.sin(9*u))
            depth=np.maximum(1,y-48)
            lanes=(np.abs(u-.019*depth)<.022)|(np.abs(u-.009*depth)<.016)
            cloud=((abs(y-12+np.rint(np.cos(x*.8)))<1.2)&(x<8))|((y==29)&(x<5))
            m=sun | cloud | (abs(y-ridge)<.85) | (lanes&(y>49)) | (stars&(y<5))
        elif scene=='Gravity Well':
            r=np.sqrt((u*1.15)**2+((v+.07)*.84)**2)
            # Sixteen radii from rest to maximum displacement (even atlas indices).
            pulse=min(f/30,1.)
            rim=.15+.24*pulse
            bend=.025*np.sin(8*u+3*v)
            distance=r+bend
            m=(abs(r-rim)<.025+.014*pulse)
            for resting,travel in ((.39,.19),(.64,.14),(.89,.095),(1.12,.065)):
                m|=abs(distance-(resting+travel*pulse))<.021+.010*pulse
            m|=stars&(r>1.05)
        elif scene=='Reactor Iris':
            a=np.arctan2(v,u)
            pulse=min(f/30,1.)
            blades=(np.sin(a*6+radius*8-2.0*pulse)>.30)&(radius>.16+.29*pulse)&(radius<.73)
            m=blades|(np.abs(radius-.81)<.030)|((abs(radius-.92)<.022)&(np.cos(a*12)>.05))
        elif scene=='Aurora Scope':
            # The top curtain leaves its center open for the live signal.
            crest=13+5*np.sin(x*.38+t)+4*np.cos(x*.17-t)
            length=6+9*(1+np.sin(x*.31-t))
            m=((y>=crest)&(y<np.minimum(31,crest+length))&((x%3==0)|(y<crest+2)))
            m|=stars&(y<31)
            ridge=83+4*np.sin(x*.37+t)+5*np.abs(np.sin(x*.51-t))
            m|=(y>=ridge)&(y<ridge+2)
        elif scene=='Prism Peaks':
            moon=(u-.56)**2+((y-22)/48)**2<.19**2
            shadow=(u-.63)**2+((y-20)/48)**2<.16**2
            m=(moon&~shadow)|(stars&(y<48))
        elif scene=='Neon Rain':
            m=(y==71)
        elif scene=='Checker Grid':
            depth=np.maximum(y-30,1)
            checker=((np.floor(76*u/depth*8)+np.floor(200/depth+f/32*2)).astype(int)&1)!=0
            m=(checker&(y>=33))|(stars&(y<26))|(y==30)
        elif scene=='Echo Vault':
            r=np.maximum(u,np.maximum(-v+.24*u*u,v*.85))
            m=(((np.sqrt(np.maximum(r,0))*5-f/32)%1)<.15)&(r>.06)
        elif scene=='Peak Console':
            m=(x==0)&(y>8)&(y<87)&((y%8)<2)
            m|=((y==4)|(y==91))&(x>1)&(x<18)
        else:
            m=np.zeros_like(x,dtype=bool)
        frames.append(m)
    return np.array(frames,dtype=bool)

def inks(scene, palette):
    """One TIA foreground byte per scanline. Ordered dithering softens color boundaries."""
    source=THEMES['Green Dream' if palette=='Classic green' else palette]
    if scene=='Echo Vault':
        # Reserve the two highlight inks for the foreground trace. Skyscape
        # supplies the gallery's blues; other Studio palettes keep their hues.
        source=[color for color in source if (color&14)<=10] or [(source[0]&240)|8]
    if scene=='Peak Console' and palette=='Green/Yellow/Red':
        source=[0x46,0x4c,0x2c,0x1c,0xde,0xca,0xc6]
    y=np.arange(192)
    z=y*(len(source)-1)/191
    i=np.floor(z).astype(int)
    frac=z-i
    dither=np.array([.125,.625,.375,.875])[y%4]
    idx=np.minimum(len(source)-1,i+(frac>dither))
    result=np.array(source,dtype='uint8')[idx]
    if palette=='Rainbow' and scene!='Echo Vault':
        # Engrave each adjacent scanline with a second luminance level.
        result=(result&240)|np.where(y%2,8,12).astype('uint8')
    if scene=='Aurora Scope':
        result[:64]=(result[:64]&240)|6
        result[64:132]=(source[-1]&240)|14
        result[132:]=(source[-1]&240)|8
    return result
# Five fixed depth slices share a waveform. Project its nine vertical levels
# into a smaller span and narrower silhouette towards the vanishing point.
ROAD_SLICES=((53,1,5),(59,2,8),(67,3,12),(78,4,16),(92,4,20))
SUN_LINES=(10,78)
ROAD_KICK_STEP=24  # One eighth of the 192-entry scanline palette.
ECHO_WHITE, ECHO_LIGHT_BLUE = 0x0e, 0x9c
@lru_cache(maxsize=1)
def road_projection():
    spans=[(0,0)]
    rows=np.zeros(104,dtype='uint8')
    for depth,(center,height,width) in enumerate(ROAD_SLICES):
        positions=np.rint(np.arange(-4,5)*height/4).astype(int)
        for offset in np.unique(positions):
            lo,hi=np.flatnonzero(positions==offset)[[0,-1]]
            span=(int(lo),int(hi)+1)
            if span not in spans:spans.append(span)
            rows[center+offset]=(spans.index(span)<<3)|depth
    return rows,spans

def power_lift(power,floor):
    # One visible row per quarter of the recent mean-square power.
    unit=8+(floor>>2)
    delta=power-floor
    return min(6,abs(delta)//unit) if delta>=0 else -min(2,abs(delta)//unit)

def description(recipe):
    from .classic import BACKGROUNDS
    from ..audio import FPS
    d=recipe.design
    wide=d.scene in WIDE
    return dict(renderer='scanline-playfield',scene=d.scene,horizontal_points=40 if wide else 20,
                amplitude_rows=spectrum.ROWS if d.scene=='Spectrum' else 16 if d.scene=='Pulse Type' else 64 if d.scene=='Five Scopes' else ROWS,visible_scanlines=192,repeat_halves=not wide and d.scene in REPEAT,
                reflect_halves=not wide and d.scene not in REPEAT,hold_fields=4,updates_per_second=FPS/4,
                skipped_scope_lines=False,scope_window_ms=(d.window_ms or 8) if d.scene in WINDOW_SCENES else None,
                background_tia=BACKGROUNDS[d.background] or 0,theme=recipe.classic_palette,
                scanline_foreground=d.scene!='Pulse Type',art_table_bytes=table_bytes(d,recipe.classic_palette),recipe=recipe.data())

@lru_cache(maxsize=32)
def _compile_scene(design, theme):
    from .classic import BACKGROUNDS, column_bit
    from .gallery_kernel import assemble
    scene=design.scene
    if scene in WIDE:
        from .wide_gallery import assets as wide_assets
        return wide_assets(design,theme)
    bg=BACKGROUNDS[design.background] or 0
    _,handlers=assemble(bg,scene not in REPEAT,separate_masks=scene=='Echo Vault',
                        row_reflection=scene=='Zero Crossing')
    image=artwork(scene,design.marquee)[[pose(scene,f) for f in range(FRAMES)]]
    bits=np.array([column_bit(i) for i in range(20)],np.uint32)
    words=image.astype(np.uint32)@bits
    unique,frames=np.unique(words.reshape(-1,ROWS),axis=0,return_inverse=True)
    tiles,inverse=np.unique(unique,return_inverse=True)
    raw=unique.astype('<u4').view('u1').reshape(-1,4)[:,:3]
    size=0
    def array(name,values,ctype='uint8_t'):
        nonlocal size
        size+=values.size*{'uint8_t':1,'uint16_t':2,'int16_t':2,'uint32_t':4}[ctype]
        return 'static const '+ctype+' '+name+'[]={'+','.join(map(str,values.flatten().tolist()))+'};\n'
    out=('#define ENCORE_GALLERY 1\n#define ENCORE_CLASSIC 1\n#define CLASSIC_TRACE 14\n'
         f'#define CLASSIC_BACKGROUND {bg}\n#define GALLERY_REFLECT {int(scene not in REPEAT)}\n'
         f'#define GALLERY_ROTATE {int(design.rotate)}\n')
    if scene!='Gravity Well':
        from .reactive import assets as reactive_assets
        out+=reactive_assets(scene,theme,array,bits)
    if scene=='Echo Vault':
        offsets=np.rint(np.linspace(0,(design.window_ms or 8)*7.85,43)).astype(int)
        out+=array('echo_offsets',offsets)
        out+=array('echo_baseline',echo_baseline())
        out+=array('echo_prefix',np.r_[0,np.bitwise_or.accumulate(bits)],'uint32_t')
        out+=f'#define ECHO_KICK_STEP {ROAD_KICK_STEP}\n'
        out+=f'#define ECHO_WHITE {ECHO_WHITE}\n#define ECHO_LIGHT_BLUE {ECHO_LIGHT_BLUE}\n'
    if scene=='Vector Highway':
        rows,spans=road_projection()
        out+='#define GALLERY_ROAD 1\n'
        out+=f'#define ROAD_KICK_STEP {ROAD_KICK_STEP}\n'
        out+=f'#define ROAD_SPANS {len(spans)}\n#define SUN_FIRST {SUN_LINES[0]}\n#define SUN_STOP {SUN_LINES[1]}\n'
        out+=array('road_rows',rows)
        out+=array('road_span',np.array([(a<<4)|b for a,b in spans]))
        out+=array('road_width',np.array([sum(column_bit(x) for x in range(20-w,20)) for _,_,w in ROAD_SLICES]),'uint32_t')
        out+=array('road_bits',bits,'uint32_t')
        out+=array('road_offsets',np.rint(np.arange(20)*(design.window_ms or 8)*31.4/19).astype(int),'uint16_t')
    if scene=="Gravity Well":
        out+="#define GALLERY_GRAVITY 1\n"
    if scene=='Echo Vault':
        # Arches keep the same PF triplet for long vertical stretches. Store
        # the end row and triplet index once per run, in raster read order.
        starts=[]; runs=[]
        for indices in inverse.reshape(len(unique),ROWS):
            starts.append(len(runs))
            ends=np.r_[np.flatnonzero(np.diff(indices))+1,ROWS]
            runs.extend((int(indices[end-1]),int(end)) for end in ends)
        assert len(tiles)<=256
        out+=array('scene_tiles',tiles,'uint32_t')+array('echo_runs',np.array(runs))
        out+=array('echo_run_starts',np.array(starts),'uint16_t')
    elif len(tiles)<=256 and len(tiles)*4+inverse.size < raw.size:
        out+=array('scene_tiles',tiles,'uint32_t')+array('scene_rows',inverse)
        out+='#define SCENE_WORD(i) scene_tiles[scene_rows[i]]\n'
    else:
        # Intern short vertical strips independently for PF0/PF1/PF2.
        # The metric is the exact size of both maps and their dictionary.
        packed=raw.reshape(len(unique),ROWS,3)
        best=None
        for span in (2,4,8,16):
            strips=packed.reshape(len(unique),ROWS//span,span,3).transpose(0,1,3,2).reshape(-1,span)
            bank,index=np.unique(strips,axis=0,return_inverse=True)
            cost=bank.size+index.size*(1 if len(bank)<=256 else 2)
            if best is None or cost<best[0]:best=(cost,span,bank,index)
        cost,span,bank,index=best
        if cost<raw.size:
            out+=array('scene_strips',bank)
            out+=array('scene_map',index,'uint8_t' if len(bank)<=256 else 'uint16_t')
            out+=f"""static inline unsigned scene_word(unsigned i) {{
    const unsigned at=(i/{span})*3, y=i%{span};
    return scene_strips[scene_map[at]*{span}+y] |
        (scene_strips[scene_map[at+1]*{span}+y]<<8) |
        (scene_strips[scene_map[at+2]*{span}+y]<<16);
}}
#define SCENE_WORD(i) scene_word(i)
"""
        else:
            out+=array('scene_bytes',raw)
            out+='#define SCENE_WORD(i) (scene_bytes[(i)*3]|(scene_bytes[(i)*3+1]<<8)|(scene_bytes[(i)*3+2]<<16))\n'
    out+=array('scene_frame',frames,'uint8_t')+array('scene_jump',np.array(handlers),'uint16_t')
    out+=array('scene_ink',inks(scene,theme))
    if scene in SCOPE:
        out+='#define GALLERY_SCOPE '+str(1 if scene=='Zero Crossing' else 2)+'\n'
        out+=array('scene_gain',np.array(GAIN))
        out+=array('scene_bits',bits,'uint32_t')
        out+=array('scene_offsets',np.rint(np.arange(20)*(design.window_ms or 8)*31.4/19).astype(int),'uint16_t')
    if scene in METER:
        out+='#define GALLERY_METER 1\n'
        if scene=='Peak Console':
            out+='#define PEAK_GAIN_SHIFTS {'+','.join(map(str,PEAK_GAIN_SHIFTS))+'}\n'
        out+=array('meter_gain',np.array(METER_GAIN))
        main=range(17,20) if scene=='Peak Console' else range(4,16)
        out+=f'#define METER_MASK {sum(column_bit(x) for x in main)}u\n'
        if scene in METER:
            masks=[sum(column_bit(x) for band in range(4) if key & (1<<band)
                       for x in range(1+4*band,4+4*band)) for key in range(16)]
            out+=array('spectral_mask',np.array(masks),'uint32_t')
            out+=array('spectral_level',spectrum_scale())
            out+=array('spectral_coef',np.rint(512*np.cos(2*np.pi*np.array(BINS)/64)).astype(int),'int16_t')
    return out,int(size)

def assets(design, theme):
    return _compile_scene(design,theme)[0]

def table_bytes(design,theme):
    return _compile_scene(design,theme)[1]

_preview_source=None
_preview_states=None

def preview_states(audio):
    # Analyze the built-in demo once. Both display paths use peak accumulation,
    # a fractional animation step and a held marker at the picture cadence.
    global _preview_source, _preview_states
    if _preview_source is audio:
        return _preview_states
    from ..visual_render import RATE
    from ..audio import FPS
    mix=audio.mean(axis=0)
    count=max(1,int(np.ceil(len(mix)*FPS/(4*RATE))))
    phase=speed=held=age=0
    states=[]
    for f in range(count):
        lo=round(f*4*RATE/FPS)
        hi=min(len(mix),max(lo+1,round((f+1)*4*RATE/FPS)))
        peak=min(15,int(np.max(abs(mix[lo:hi:4]))*16))
        level=METER_GAIN[peak]
        if level>=held:
            held,age=level,5
        elif age:
            age-=1
        else:
            held=max(0,held-1)
        speed+=peak
        phase=(phase+1+speed//16)%32
        speed%=16
        states.append((phase,level,held))
    _preview_source,_preview_states=audio,states
    return states

_gravity_source=None
_gravity_states=None
_highway_states=None
_reactive_states=None

def gravity_preview_states(audio):
    """Replay the cartridge's fixed-point detector at one sample per scanline pair."""
    global _gravity_source, _gravity_states, _highway_states, _reactive_states
    if _gravity_source is audio:
        return _gravity_states
    from ..audio import FPS
    from ..visual_render import RATE
    mix=audio.mean(axis=0)
    fields=max(1,int(np.ceil(len(mix)*FPS/RATE)))
    at=np.rint(np.arange(fields*131)*RATE/(131*FPS)).astype(int)
    pcm=np.clip(np.floor(mix[np.minimum(at,len(mix)-1)]*16),-16,14).astype(int)
    low=smooth=previous=radius=color=0
    gravity_activity=gravity_phase=0
    gravity_floor=gravity_lock=gravity_hit=0
    gravity_old=gravity_previous=gravity_smoothed=0
    states=[]
    road=[]
    squares=average=lift=0
    sun=5
    reactive=[]
    react_floor=react_lock=react_hit=react_radius=0
    fast=flash=top=bottom=site=rain_x=0
    echo_phase=echo_boost=0
    peaks=[0,0,0]
    trail=np.zeros((3,20),int)
    pools=[(0,0)]*3
    drops=[0]*16
    rain_wind=[0]*4
    rain_last=rain_change=rain_average=rain_hold=0
    rain_direction=-1
    incoming=0
    for i,row in enumerate(pcm.reshape(-1,131)):
        if i%4==0:
            visible_drops=[]
            for age,mask in enumerate(drops):
                wind=rain_wind[age//4]
                visible_drops.append(((mask<<wind)&0xfffff) if wind>=0 else mask>>-wind)
            reactive.append((flash,react_radius,top,bottom,trail.copy(),tuple(pools),tuple(visible_drops),echo_phase))
            top=bottom=incoming=0
        top=max(top,int(row.max()))
        bottom=max(bottom,-int(row.min()))
        incoming|=1<<((rain_x+(i%4)*5+((int(row[39])+16)>>1))%20)

        squares+=int(row@row)
        gravity_activity+=int(np.abs(row).sum())
        total=0
        for sample in row.tolist():
            rain_change+=abs(sample-rain_last)
            rain_last=sample
            low+=(sample*256-low)>>3
            smooth+=(low-smooth)>>3
            total+=abs(smooth)
            fast+=(sample*256-fast)>>1
            peaks[0]=max(peaks[0],abs(sample*256-fast))
            peaks[1]=max(peaks[1],abs(fast-smooth))
            peaks[2]=max(peaks[2],abs(smooth))
        energy=total>>8
        # Compare overlapping three-field means. Summing before the onset
        # test suppresses the field-to-field ripple of a held bass note.
        gravity_energy=(gravity_old+gravity_previous+energy+1)//3
        gravity_old,gravity_previous=gravity_previous,energy
        rise=gravity_energy-gravity_floor
        if gravity_lock: gravity_lock-=1
        elif rise>3+(gravity_floor>>4) and gravity_energy>gravity_smoothed+1:
            gravity_hit=max(gravity_hit,min(15,10+(rise>>3)))
            gravity_lock=6
        gravity_floor+=rise>>(1 if gravity_lock and rise>0 else 3)
        gravity_smoothed=gravity_energy
        rise=energy-react_floor
        if react_lock: react_lock-=1
        elif rise>8+(react_floor>>3) and energy>previous+3:
            react_hit=max(react_hit,min(15,6+(rise>>4)))
            react_lock=7
        react_floor+=(energy-react_floor)>>(1 if react_lock and rise>0 else 3)
        previous=energy
        if i%4==3:
            power=squares>>5
            lift=power_lift(power,average)
            average+=(power-average)>>3
            squares=0
            flash=react_hit
            echo_boost=3 if react_hit else max(0,echo_boost-1)
            echo_phase=(echo_phase+1+echo_boost)%32
            react_radius=max(react_radius*2//3,react_hit)
            sun=(sun+5+(ROAD_KICK_STEP if react_hit else 0))%192
            trail[:,1:]=trail[:,:-1]
            trail[:,0]=np.minimum(11,np.array(peaks)//[256,256,128])
            peaks=[0,0,0]
            pools=[(age+1 if age else 0,size) for age,size in pools]
            if react_hit:
                site=(site+1)%3
                pools[site]=(1,2+(react_hit>>1))
            speed=gravity_activity>>7
            gravity_activity=0
            radius=max(radius*2//3,gravity_hit)
            if speed:
                gravity_phase=(gravity_phase+4+min(24,speed))&255
                radius=max(radius,(min(gravity_phase,256-gravity_phase)+8)>>4)
            if gravity_hit: color=(color+6)%192
            gravity_hit=0
            react_hit=0
            drops=[incoming,*drops[:-1]]
            rain_x=(rain_x+3)%20
            rise=rain_change-rain_average
            wind=rain_wind[0]
            if not rain_hold and rise>16+(rain_average>>3):
                rain_direction=-rain_direction
                wind=rain_direction*(2 if rise>32+(rain_average>>2) else 1)
                rain_hold=3
            else:
                rain_hold=max(0,rain_hold-1)
                if rain_hold<2:
                    wind+=(wind<0)-(wind>0)
            rain_wind=[wind,*rain_wind[:3]]
            rain_average+=rise>>2
            rain_change=0
        if i%4==0:
            states.append((radius,color))
            road.append((lift,sun))
    _reactive_states=reactive
    _highway_states=road
    _gravity_source,_gravity_states=audio,states
    return states

BINS=(1,4,12,24)
PEAK_GAIN_SHIFTS=(7,6,4,4)  # Display gain of +3, +6, +12, +12 dB relative to a shift of 8.

def spectrum_scale():
    # Log-like mapping of squared Goertzel amplitude to 15 meter segments.
    return np.rint(15*np.log1p(np.sqrt(np.arange(256)*256)/16)/np.log(17)).astype('uint8')

def spectrum_preview(audio,field,bins=BINS):
    from ..audio import FPS
    from ..visual_render import RATE
    levels=[]
    for j,k in enumerate(bins):
        # The firmware samples one band per field and publishes all four together.
        band_field=(field-1)*4+j%4
        first=band_field/FPS
        idx=np.rint((first+np.arange(64)/(FPS*131))*RATE).astype(int)%audio.shape[1]
        samples=np.clip(np.floor(audio[:,idx].mean(axis=0)*16),-16,14)
        power=abs(np.fft.rfft(samples)[k])**2
        shift=PEAK_GAIN_SHIFTS[j] if tuple(bins)==BINS else 8
        levels.append(spectrum_scale()[min(255,int(power)>>shift)])
    return levels

def echo_baseline():
    return np.rint(18.5-np.arange(43)*18/42).astype(int)


def echo_leg_ink(row):
    return np.where((row>=20)&(row<76),ECHO_WHITE,ECHO_LIGHT_BLUE)


def preview(recipe,analysis):
    from ..visual_render import RATE, RGB
    from ..audio import FPS
    from .classic import BACKGROUNDS
    d=recipe.design
    field=int(analysis.seconds*FPS)//4
    start=round(field*4*RATE/FPS)
    n=analysis.audio.shape[1]
    signal=analysis.audio
    color_offset=(1+field//4)*2%192
    if d.scene in WIDE:
        from .wide_gallery import preview as wide_preview
        return wide_preview(recipe,signal,field)
    gravity_preview_states(signal)
    flash,radius,top,bottom,trail,pools,drops,echo_phase=_reactive_states[field%len(_reactive_states)]
    if d.scene=='Vector Highway':
        lift,color_offset=_highway_states[field%len(_highway_states)]
        frame=0
    elif d.scene=='Echo Vault':
        frame=echo_phase
        _,color_offset=_highway_states[field%len(_highway_states)]
    elif d.scene=='Gravity Well':
        states=gravity_preview_states(signal)
        frame,color_offset=states[field%len(states)]
    else:
        states=preview_states(signal)
        frame,level,held=states[field%len(states)]
        color_offset=5*(field+1)%192
    if d.scene=='Reactor Iris': frame=radius
    pixels=artwork(d.scene,d.marquee)[pose(d.scene,frame)].copy()
    if d.scene=='Vector Highway':
        from ..audio import FPS
        # The hardware takes the waveform from the retiring field's audio queue.
        first=start-round(RATE/FPS)+round(120*RATE/(FPS*524))
        idx=first+np.rint(np.linspace(0,(d.window_ms or 8)*RATE/1000,20)).astype(int)
        levels=np.clip(np.floor(signal[:,idx%n].mean(axis=0)*16).astype(int),-16,14)
        ordinate=np.clip(4-(levels>>1),0,8)
        previous=np.r_[ordinate[0],ordinate[:-1]]
        rows,spans=road_projection()
        for y in range(46,96):
            entry=int(rows[y+lift])
            lo,hi=spans[entry>>3]
            if hi>lo:
                w=ROAD_SLICES[entry&7][2]
                pixels[y,-w:]|=((np.minimum(ordinate,previous)<hi)&(np.maximum(ordinate,previous)>=lo))[-w:]
    from . import reactive
    if d.scene=='Echo Vault':
        legs=np.zeros_like(pixels)
        offsets=np.rint(np.linspace(0,(d.window_ms or 8)*7.85,43)).astype(int)
        at=start-round(RATE/FPS)+np.rint((offsets-offsets[-1])*RATE/(131*FPS)).astype(int)
        samples=np.where(at>=0,signal[:,at%n].mean(axis=0),0)
        levels=np.clip(np.floor(samples*16),-16,14).astype(int)
        x=np.clip(echo_baseline()+(levels>>1),0,19)
        x[0]=echo_baseline()[0]
        for depth,(a,b) in enumerate(zip(np.r_[x[0],x[:-1]],x)):
            legs[[42-depth,53+depth],min(a,b):max(a,b)+1]=True
    elif d.scene=='Neon Rain':
        for age,mask in enumerate(drops):
            pixels[age*4:age*4+2]|=np.array([bool(mask>>x&1) for x in range(20)])
        for site,(age,size) in enumerate(pools):
            if 0<age<=size:
                r=min(7,age-1+(size>6))
                pixels[75+site*7:82+site*7]|=reactive.puddles()[site,r]
    elif d.scene=='Prism Peaks':
        for k,heights in enumerate(trail):
            for x,h in enumerate(heights):
                prev=heights[min(x+1,19)]
                pixels[47+20*k-max(h,prev):48+20*k-min(h,prev),19-x]=True
    elif d.scene=='Zero Crossing':
        pixels[3:6,20-round(top*20/16):]=True
        pixels[90:93,20-round(bottom*20/16):]=True
    if d.scene in SCOPE:
        span=(d.window_ms or 8)*RATE/1000
        levels=np.clip(np.floor(signal[:,(start+np.rint(np.linspace(0,span,20)).astype(int))%n].mean(axis=0)*16),-16 if d.scene=='Zero Crossing' else -15,14).astype(int)
        y0=48
        thickness=1 if d.scene=='Zero Crossing' else 2
        depths=np.asarray(GAIN)[np.abs(levels)]
        heights=y0-np.sign(levels)*(depths if d.scene=='Zero Crossing' else depths//3)
        last=heights[-1] if d.scene=='Zero Crossing' else heights[0]
        for col,y in enumerate(heights):
            pixels[min(last,y):max(last,y)+thickness,col]=True
            last=y
    if d.scene=='Peak Console':
        console=d.scene=='Peak Console'
        bands=spectrum_preview(signal,field) if console else ()
        for row in range(96):
            if meter(row,level,held,console):
                pixels[row,slice(17,20) if console else slice(4,16)]=True
            depth=86-row
            if console and 0<=depth<80:
                for j,value in enumerate(bands):
                    if depth//5<value:pixels[row,1+4*j:4+4*j]=True
    ink=inks(d.scene,recipe.classic_palette)
    if d.rotate:
        shifted=np.roll(ink,-color_offset)
        if d.scene=='Gravity Well': ink=shifted
        else:
            ink=ink.copy()
            colors=reactive.palette(recipe.classic_palette)
            for lo,hi in reactive.REGIONS.get(d.scene,()):
                ink[lo:hi]=shifted[lo:hi]
            if flash and d.scene not in ('Vector Highway','Echo Vault'):
                regions=reactive.IRIS_FLASH_REGIONS if d.scene=='Reactor Iris' else reactive.REGIONS.get(d.scene,())
                for lo,hi in regions:
                    ink[lo:hi]=max(colors,key=lambda c:c&14)
    if d.scene=='Echo Vault':
        bg=BACKGROUNDS[d.background] or 0
        half=np.where(pixels.repeat(2,axis=0),ink[:,None],bg)
        half[::2]=np.where(legs,bg,half[::2])
        scope_rows=legs.any(axis=1)
        half[1::2][scope_rows]=np.where(legs[scope_rows],echo_leg_ink(np.arange(96)[scope_rows])[:,None],bg)
        return RGB[np.concatenate((half,half[:,::-1]),axis=1).repeat(4,axis=1)>>1], SCENES[d.scene][1]
    full=np.concatenate((pixels,pixels if d.scene in REPEAT else pixels[:,::-1]),axis=1)
    if d.scene=='Zero Crossing':
        for band in (slice(3,6),slice(90,93)):
            full[band,20:]=pixels[band,::-1]
    indices=np.where(full.repeat(2,axis=0).repeat(4,axis=1),ink[:,None],BACKGROUNDS[d.background] or 0)
    return RGB[indices>>1], SCENES[d.scene][1]+'  •  96 rows · 4-field hold'

def meter(y,level,held,console):
    d=(86 if console else 76)-y
    step=5 if console else 2
    return 0<=d<16*step and ((d<level*step and (console or d%step<step-1)) or d==held*step)
