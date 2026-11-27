from pathlib import Path
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
import numpy as np
from modmagic.encore_arm import gallery
from modmagic.encore_arm.classic import Design
from modmagic.encore_arm.pack import _write_classic_assets
from modmagic.visual_recipe import Presets, Recipe, classic_recipe, output_issue
from modmagic.visual_render import Analysis,RATE

class ScanlineGalleryTest(unittest.TestCase):
    def test_each_preset_reaches_cartridge_assets_and_preview(self):
        audio=np.zeros((4,RATE),dtype=np.float32)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            geometries=set()
            for name in gallery.SCENES:
                recipe=replace(classic_recipe(),design=Design(scene=name,marquee='CHILDREN',rotate=True))
                with self.subTest(scene=name):
                    self.assertIsNone(output_issue(recipe,'encore-arm','2x'))
                    self.assertTrue(output_issue(recipe,'encore-arm','1x'))
                    Presets.export(path/'scene.json',recipe)
                    saved=Presets.import_recipe(path/'scene.json')
                    self.assertEqual(saved,recipe)
                    _write_classic_assets(path,{'visualization':saved.data()})
                    self.assertIn('#define ENCORE_GALLERY 1',(path/'scope_assets.h').read_text())
                    picture,_=gallery.preview(saved,Analysis(audio,.52))
                    same,_=gallery.preview(saved,Analysis(audio,.53))
                    self.assertEqual(picture.shape,(192,160,3))
                    np.testing.assert_array_equal(picture,same)
                    geometries.add((picture!=0).any(axis=2).tobytes())
                    if name=='Zero Crossing':
                        np.testing.assert_array_equal(np.flatnonzero(picture.any(axis=(1,2))),[96,97])
                        self.assertTrue(picture[96:98].any(axis=2).all())
            self.assertGreaterEqual(len(geometries),len(gallery.SCENES)-1) # Silent scopes and spectra may both be blank.

    def test_zero_crossing_has_a_one_row_trace_on_either_side_of_zero(self):
        recipe=replace(classic_recipe(),design=Design(scene='Zero Crossing'))
        for level in (4,-4):
            audio=np.full((4,RATE),level/16,np.float32)
            image,_=gallery.preview(recipe,Analysis(audio,.52))
            height=48-int(np.sign(level))*gallery.GAIN[abs(level)]
            # Between the peak meters, a constant signal lights only its own row.
            rows=image[::2].any(axis=2)
            expected=np.zeros((80,160),bool)
            expected[height-8]=True
            np.testing.assert_array_equal(rows[8:88],expected)
            centered=np.zeros(160,bool)
            centered[60:100]=True  # A quarter-scale peak extends 20 pixels each way.
            for band,active in ((slice(3,6),level>0),(slice(90,93),level<0)):
                np.testing.assert_array_equal(rows[band],np.tile(centered & active,(3,1)))

    def test_console_discriminates_its_four_frequency_bands(self):
        from modmagic.audio import FPS
        t=np.arange(RATE)/RATE
        for i,k in enumerate(gallery.BINS):
            tone=.3*np.sin(2*np.pi*(FPS*131*k/64)*t)
            measured=gallery.spectrum_preview(np.tile(tone,(4,1)),4)
            self.assertEqual(np.argmax(measured),i)
            self.assertGreater(measured[i],max(v for j,v in enumerate(measured) if j!=i)+5)

    def test_gravity_accents_a_bass_onset_and_returns_to_rest_in_silence(self):
        # Start off the four-field boundary so an onset must survive until
        # the next picture. A held bass note should trigger once.
        audio=np.zeros((4,2*RATE),dtype=np.float32)
        t=np.arange(RATE)/RATE
        start=round(.35*RATE)
        audio[:,start:start+RATE]=.55*np.sin(2*np.pi*80*t)
        states=gallery.gravity_preview_states(audio)
        radii,colors=np.array(states).T
        self.assertTrue(np.all(radii[:5]==0))
        self.assertGreaterEqual(max(radii[5:8]),10)
        self.assertGreater(np.ptp(radii[10:20]),3)
        self.assertTrue(np.all(radii[-5:]==0))
        self.assertEqual(len(set(colors)),2)

    def test_gravity_keeps_moving_during_a_quiet_treble_passage(self):
        audio=np.tile(.18*np.sin(2*np.pi*1500*np.arange(2*RATE)/RATE),(4,1))
        radii,colors=np.asarray(gallery.gravity_preview_states(audio)).T
        for start in (8,16,22):
            self.assertGreater(np.ptp(radii[start:start+8]),1)
        self.assertEqual(len(set(colors[8:])),1)

    def test_gravity_soft_accents_push_past_the_between_beat_motion(self):
        from modmagic.audio import FPS
        t=np.arange(3*RATE)/RATE
        level=np.full_like(t,.20)
        accents=(.65,1.25,1.85,2.45)
        for onset in accents:
            active=t>=onset
            level[active]+=.03*np.exp(-12*(t[active]-onset))
        mix=level*np.sin(2*np.pi*60*t)+.10*np.sin(2*np.pi*1200*t)
        radius,color=np.asarray(gallery.gravity_preview_states(np.tile(mix,(4,1)))).T
        hits=np.flatnonzero(np.diff(color))+1
        self.assertEqual(len(hits),1+len(accents))  # Includes the initial note.
        for hit,onset in zip(hits[1:],accents):
            self.assertGreaterEqual(hit*4/FPS,onset)
            self.assertLess(hit*4/FPS-onset,.12)
            self.assertGreaterEqual(radius[hit],10)
        self.assertEqual(sum(bool(s[0]) for s in gallery._reactive_states),1)

    def test_highway_holds_depth_and_colors_only_the_sun_on_bass(self):
        quiet=np.zeros((4,2*RATE),dtype=np.float32)
        recipe=replace(classic_recipe(),classic_palette='Rainbow',
                       design=Design(scene='Vector Highway',rotate=True))
        still,_=gallery.preview(recipe,Analysis(quiet,0.2))
        later,_=gallery.preview(recipe,Analysis(quiet,1.6))
        np.testing.assert_array_equal(still.any(axis=2),later.any(axis=2))
        self.assertFalse(np.array_equal(still,later))
        audio=quiet.copy()
        start=round(.4*RATE)
        t=np.arange(RATE//2)/RATE
        audio[:,start:start+len(t)]=.55*np.sin(2*np.pi*90*t)
        pulse,_=gallery.preview(recipe,Analysis(audio,.54))
        steady,_=gallery.preview(replace(recipe,design=replace(recipe.design,rotate=False)),Analysis(audio,.54))
        lo,hi=gallery.SUN_LINES
        self.assertTrue(np.any(pulse[lo:hi]!=steady[lo:hi]))
        np.testing.assert_array_equal(pulse[hi:],steady[hi:])
        np.testing.assert_array_equal(pulse[:lo],steady[:lo])
        self.assertFalse(np.array_equal(pulse[100:],still[100:]))
        self.assertEqual(gallery.power_lift(80,80),0)
        self.assertGreater(gallery.power_lift(180,80),0)
        self.assertLess(gallery.power_lift(20,80),0)

    def test_highway_keeps_the_palette_advance_after_a_kick(self):
        from modmagic.audio import FPS
        from modmagic.visual_render import RGB
        recipe=replace(classic_recipe(),classic_palette='Desert Sunset',
                       design=Design(scene='Vector Highway',rotate=True))
        audio=np.zeros((4,2*RATE),np.float32)
        start=RATE//2
        t=np.arange(RATE//8)/RATE
        audio[:,start:start+len(t)]=.6*np.sin(2*np.pi*80*t)
        gallery.gravity_preview_states(audio)
        phases=np.array([phase for _,phase in gallery._highway_states])
        steps=np.diff(phases)%192
        kicks=np.flatnonzero(steps!=5)
        self.assertEqual(len(kicks),1)
        self.assertEqual(steps[kicks[0]],5+gallery.ROAD_KICK_STEP)
        sky=gallery.inks('Vector Highway',recipe.classic_palette)
        lo,hi=gallery.SUN_LINES
        for picture in (kicks[0]+1,kicks[0]+2,len(phases)-1):
            image,_=gallery.preview(recipe,Analysis(audio,(picture*4+.5)/FPS))
            pixels=image[lo:hi]
            rows,cols=np.nonzero(pixels.any(axis=2))
            self.assertGreater(len(rows),0)
            expected=RGB[sky[(rows+lo+phases[picture])%192]>>1]
            np.testing.assert_array_equal(pixels[rows,cols],expected)

    def test_rain_has_quiet_water_and_reacts_to_a_quiet_bass_attack(self):
        quiet=np.zeros((4,2*RATE),np.float32)
        sound=quiet.copy()
        n=RATE//3
        sound[:,RATE//2:RATE//2+n]=.16*np.sin(2*np.pi*75*np.arange(n)/RATE)
        recipe=replace(classic_recipe(),design=Design(scene='Neon Rain',rotate=True))
        still,_=gallery.preview(recipe,Analysis(quiet,.7))
        self.assertFalse(still[150:].any())
        wet=[gallery.preview(recipe,Analysis(sound,t))[0][150:].any()
             for t in np.arange(.53,.9,.065)]
        self.assertTrue(any(wet))
        from modmagic.encore_arm.reactive import REGIONS
        self.assertEqual(REGIONS['Neon Rain'],((146,192),))

    def test_rain_accents_push_existing_drops_in_both_directions(self):
        from modmagic.audio import FPS
        quiet=np.zeros((4,4*RATE),np.float32)
        sound=quiet.copy()
        # A brief high note between the spawn samples of two separate pictures.
        for picture in (18,36):
            start=round((4*picture+.1)*RATE/FPS)
            n=round(.12*RATE/FPS)
            sound[:,start:start+n]=.9*np.sin(2*np.pi*1800*np.arange(n)/RATE)
        def masks(audio):
            gallery.gravity_preview_states(audio)
            return [s[6] for s in gallery._reactive_states]
        still,wind=masks(quiet),masks(sound)
        for pic,direction in ((19,1),(37,-1)):
            for band in range(4):
                age=band*4+2
                base=still[pic+band][age]
                moved=wind[pic+band][age]
                self.assertNotEqual(base,moved)
                self.assertIn(moved,[(base<<d)&0xfffff if direction==1 else base>>d for d in (1,2)])
                self.assertEqual(wind[pic+band-1][age],still[pic+band-1][age])
            self.assertEqual(wind[pic+9],still[pic+9])

    def test_asymmetric_title_and_independent_voices(self):
        from modmagic.encore_arm.wide_gallery import title_frames
        from modmagic.encore_arm.marquee_font import ROWS
        from modmagic.visual_assets import FONT
        self.assertEqual(set(ROWS)|{' '},set(FONT))
        for glyph in ROWS.values():
            rows=bytes.fromhex(glyph)
            self.assertEqual(len(rows),9)
            self.assertLess(max(rows),128)
        title=title_frames('ONLY YOU')
        self.assertEqual(title.shape[1:],(9,40))
        self.assertFalse(np.array_equal(title[:,:,:20],title[:,:,20:]))
        for text in ('I','ONLY YOU','AN 18 LETTER TITLE'):
            scroll=title_frames(text)
            np.testing.assert_array_equal(scroll[:,:,1:],np.roll(scroll,-1,axis=0)[:,:,:-1])
            self.assertTrue((~scroll.any(axis=(1,2))).any())
        marquee=replace(classic_recipe(),classic_palette='Fantasy',
                        design=Design(scene='Pulse Type',marquee='ONLY YOU',rotate=True))
        silence=np.zeros((4,RATE),np.float32)
        active=np.random.default_rng(1).uniform(-1,1,silence.shape)
        first,_=gallery.preview(marquee,Analysis(silence,.1))
        same,_=gallery.preview(marquee,Analysis(active,.1))
        later,_=gallery.preview(marquee,Analysis(silence,.7))
        np.testing.assert_array_equal(first,same)
        self.assertFalse(np.array_equal(first[42:150],later[42:150]))
        np.testing.assert_array_equal(first[150:].any(axis=2),later[150:].any(axis=2))
        self.assertFalse(np.array_equal(first[150:],later[150:]))
        quiet=np.zeros((4,RATE),np.float32)
        voice=quiet.copy()
        voice[1]=np.sin(2*np.pi*173*np.arange(RATE)/RATE)
        recipe=replace(classic_recipe(),design=Design(scene='Five Scopes',window_ms=20))
        base,_=gallery.preview(recipe,Analysis(quiet,.4))
        live,_=gallery.preview(recipe,Analysis(voice,.4))
        np.testing.assert_array_equal(base[:64,:80],live[:64,:80])
        np.testing.assert_array_equal(base[64:128],live[64:128])
        self.assertFalse(np.array_equal(base[:64,80:],live[:64,80:]))
        self.assertFalse(np.array_equal(base[128:],live[128:]))
        self.assertIn('#define WIDE_VOICE_SLOTS 64',gallery.assets(recipe.design,recipe.classic_palette))
        self.assertFalse(base.any())
        old_data=recipe.data()
        del old_data['design']['grid_filled']
        dotted=Recipe.read(old_data)
        self.assertFalse(dotted.design.grid_filled)
        np.testing.assert_array_equal(np.flatnonzero(gallery.preview(dotted,Analysis(quiet,.4))[0].any(axis=(1,2))),[32,96,160])
        for step in range(-31,33):
            voice[:]=0
            voice[1]=step/60
            filled,_=gallery.preview(recipe,Analysis(voice,.4))
            lo,hi=sorted((32-step,32))
            np.testing.assert_array_equal(np.flatnonzero(filled[:64,120].any(axis=1)),np.arange(lo,hi+1) if step else [])
            self.assertFalse(filled[:128,76:84].any())
            dots,_=gallery.preview(dotted,Analysis(voice,.4))
            np.testing.assert_array_equal(np.flatnonzero(dots[:64,120].any(axis=1)),[32-step])

    def test_echo_renders_one_mixed_scope_in_four_mirrored_legs(self):
        recipe=replace(classic_recipe(),design=Design(scene='Echo Vault',window_ms=12,background='Black'))
        tone=.8*np.sin(2*np.pi*165*np.arange(RATE)/RATE)
        reference=None
        for ch in range(4):
            audio=np.zeros((4,RATE),np.float32)
            audio[ch]=tone
            image,_=gallery.preview(recipe,Analysis(audio,.43))
            if reference is None: reference=image
            np.testing.assert_array_equal(image,reference)
        np.testing.assert_array_equal(reference,reference[:,::-1])
        # Opposite channel signals cancel in the shared audio mix.
        audio=np.stack([tone,-tone,tone,-tone])
        cancelled,_=gallery.preview(recipe,Analysis(audio,.43))
        silent,_=gallery.preview(recipe,Analysis(np.zeros_like(audio),.43))
        np.testing.assert_array_equal(cancelled,silent)
        self.assertFalse(np.array_equal(reference,silent))
        desc=gallery.description(recipe)
        self.assertTrue(desc['reflect_halves'])
        self.assertEqual((desc['amplitude_rows'],desc['scope_window_ms']),(96,12))

    def test_echo_vault_masks_arches_under_the_fixed_scope_highlights(self):
        from modmagic.visual_render import RGB
        recipe=replace(classic_recipe(),classic_palette='Skyscape',
                       design=Design(scene='Echo Vault',background='Black',rotate=True))
        audio=np.zeros((4,RATE),np.float32)
        # With silence the scope's diagonal is known pixel for pixel.
        xs=gallery.echo_baseline()
        legs=np.zeros((96,20),bool)
        for d,(a,b) in enumerate(zip(np.r_[xs[0],xs[:-1]],xs)):
            legs[[42-d,53+d],min(a,b):max(a,b)+1]=True
        crosses=0
        for seconds in (.1,.4,.8):
            pic,_=gallery.preview(recipe,Analysis(audio,seconds))
            vault=pic[::2,2:80:4]
            scope=pic[1::2,2:80:4]
            self.assertFalse(vault[legs].any())
            rows,cols=np.nonzero(legs)
            np.testing.assert_array_equal(scope[rows,cols],RGB[gallery.echo_leg_ink(rows)>>1])
            arches=gallery.artwork('Echo Vault')[::2]
            poses=np.flatnonzero(np.all((arches&~legs)==vault.any(2),axis=(1,2)))
            self.assertEqual(len(poses),1)
            crosses+=np.sum(arches[poses[0]]&legs)
        self.assertGreater(crosses,0)

    def test_echo_tunnel_accelerates_on_attack_and_recovers(self):
        audio=np.zeros((4,2*RATE),np.float32)
        t=np.arange(RATE//8)/RATE
        audio[:,RATE//2:RATE//2+len(t)]=.7*np.sin(2*np.pi*80*t)
        gallery.gravity_preview_states(audio)
        phases=np.array([state[-1] for state in gallery._reactive_states])
        hits=np.flatnonzero([state[0] for state in gallery._reactive_states])
        self.assertEqual(len(hits),1)
        increments=np.diff(phases)%32
        hit=hits[0]
        self.assertTrue(np.all(increments[:hit-1]==1))
        np.testing.assert_array_equal(increments[hit-1:hit+3],[4,3,2,1])
        self.assertTrue(np.all(increments[hit+3:]==1))

    def test_spectrum_resolves_all_ten_bands(self):
        from modmagic.encore_arm import spectrum
        self.assertEqual(len(spectrum.BINS),10)
        self.assertFalse(spectrum.levels(np.zeros(64)).any())
        for i,k in enumerate(spectrum.BINS):
            tone=np.rint(3*np.sin(2*np.pi*k*np.arange(64)/64))
            measured=spectrum.levels(tone)
            self.assertEqual(np.argmax(measured),i)
            self.assertEqual(measured[i],spectrum.ROWS)

    def test_spectrum_fills_alternate_columns_and_cycles_the_selected_colors(self):
        from unittest.mock import patch
        from modmagic.encore_arm import spectrum
        heights=np.array([14,12,10,8,6,5,4,3,2,1])
        audio=np.zeros((4,RATE))
        colors=[36,54,76,98]
        with patch.object(spectrum,'levels',return_value=heights):
            draw=lambda frame,rotate: spectrum.preview(audio,frame,colors,rotate,0)
            first,cycled=draw(1,True),draw(6,True)
            np.testing.assert_array_equal(first,draw(6,False))
        for x in range(40):
            block=first[:,4*x:4*x+4]
            if x%2==0:
                self.assertFalse(block.any())
            else:
                band=(abs(x-20)-1)//2
                expected=np.arange(192)>=(14-heights[band])*14
                np.testing.assert_array_equal(block!=0,np.tile(expected[:,None],(1,4)))
        np.testing.assert_array_equal(first!=0,cycled!=0)
        self.assertTrue(np.all(first[first!=0]!=cycled[first!=0]))

    def test_legacy_recipe_and_scanline_ink(self):
        self.assertEqual(Recipe.read({'mode':'classic'}).design.scene,'')
        inks=gallery.inks('Zero Crossing','Rainbow')
        self.assertTrue(np.all(inks[:-1]!=inks[1:]))
        self.assertGreaterEqual(len(np.unique(inks)),20)
