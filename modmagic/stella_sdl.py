"""SDL2 video and audio output for the low-latency Windows Stella preview."""
import ctypes as ct
import os
from pathlib import Path


class AudioSpec(ct.Structure):
    _fields_ = [
        ("freq", ct.c_int), ("format", ct.c_uint16),
        ("channels", ct.c_uint8), ("silence", ct.c_uint8),
        ("samples", ct.c_uint16), ("padding", ct.c_uint16),
        ("size", ct.c_uint32), ("callback", ct.c_void_p),
        ("userdata", ct.c_void_p),
    ]


def sdl_path(stella=None):
    override = os.environ.get("SDL2_PATH")
    roots = [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")]
    paths = ([stella.with_name("SDL2.dll")] if stella and stella.is_file() else [])
    paths.extend([Path(override)] if override else [])
    paths.append(Path(__file__).with_name("SDL2.dll"))
    paths.extend(Path(root) / "Stella" / "SDL2.dll" for root in roots if root)
    for path in paths:
        if path.is_file():
            return path.resolve()
    raise OSError("Could not locate Stella's SDL2.dll. Set SDL2_PATH to its full path.")


def _load_sdl():
    return ct.CDLL(str(sdl_path()))


def _configure(sdl):
    u, i, p, s = ct.c_uint32, ct.c_int, ct.c_void_p, ct.c_char_p
    audio = ct.POINTER(AudioSpec)
    signatures = {
        "SetMainReady": (None,), "Init": (i, u), "Quit": (None,),
        "GetError": (s,), "SetHint": (i, s, s),
        "CreateWindow": (p, s, i, i, i, i, u), "DestroyWindow": (None, p),
        "CreateRenderer": (p, p, i, u), "DestroyRenderer": (None, p),
        "RenderSetLogicalSize": (i, p, i, i), "SetRenderDrawColor": (i, p, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8),
        "RenderClear": (i, p), "RenderCopy": (i, p, p, p, p), "RenderPresent": (None, p),
        "CreateTexture": (p, p, u, i, i, i), "DestroyTexture": (None, p),
        "UpdateTexture": (i, p, p, p, i), "PollEvent": (i, p),
        "OpenAudioDevice": (u, s, i, audio, audio, i), "CloseAudioDevice": (None, u),
        "PauseAudioDevice": (None, u, i), "QueueAudio": (i, u, p, u),
        "GetQueuedAudioSize": (u, u),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(sdl, "SDL_" + name)
        fn.restype, fn.argtypes = result, args


class SDLPlayer:
    def __init__(self, title, audio_rate, *, hidden=False):
        self.sdl = _load_sdl()
        _configure(self.sdl)
        self.started = False
        self.device = 0
        self.window = self.renderer = self.texture = None
        self.texture_size = None
        self.event = ct.create_string_buffer(64)
        s = self.sdl
        s.SDL_SetMainReady()
        self._check(s.SDL_Init(0x10 | 0x20), "Initialize SDL audio and video")
        self.started = True
        try:
            s.SDL_SetHint(b"SDL_RENDER_SCALE_QUALITY", b"0")
            # Center a resizable window. SDL letterboxes the 4:3 image on resize.
            flags = 0x20 | (0x8 if hidden else 0x4)
            self.window = s.SDL_CreateWindow(title.encode("utf-8"), 0x2FFF0000, 0x2FFF0000, 640, 480, flags)
            self._require(self.window, "Open the playback window")
            self.renderer = s.SDL_CreateRenderer(self.window, -1, 2)
            if not self.renderer:
                self.renderer = s.SDL_CreateRenderer(self.window, -1, 1)
            self._require(self.renderer, "Create the video renderer")
            self._check(s.SDL_RenderSetLogicalSize(self.renderer, 640, 480), "Set the picture aspect")
            self._check(s.SDL_SetRenderDrawColor(self.renderer, 0, 0, 0, 255), "Set the letterbox color")
            desired = AudioSpec(freq=round(audio_rate), format=0x8010, channels=2, samples=512)
            self.device = s.SDL_OpenAudioDevice(None, 0, ct.byref(desired), None, 0)
            self._require(self.device, "Open the audio output")
            s.SDL_PauseAudioDevice(self.device, 0)
        except BaseException:
            self.close()
            raise

    def _require(self, value, action):
        if not value:
            message = self.sdl.SDL_GetError() or b"unknown SDL error"
            raise RuntimeError(f"{action}: {message.decode('utf-8', errors='replace')}")

    def _check(self, result, action):
        self._require(result == 0, action)

    def video(self, p, w, h, pitch):
        if not p:
            return
        s = self.sdl
        if (w, h) != self.texture_size:
            if self.texture:
                s.SDL_DestroyTexture(self.texture)
            # libretro requests XRGB8888. The pitch includes the core's line padding.
            self.texture = s.SDL_CreateTexture(self.renderer, 0x16161804, 1, w, h)
            self._require(self.texture, "Create the video texture")
            self.texture_size = (w, h)
        self._check(s.SDL_UpdateTexture(self.texture, None, p, pitch), "Upload the video frame")
        self._check(s.SDL_RenderClear(self.renderer), "Clear the video frame")
        self._check(s.SDL_RenderCopy(self.renderer, self.texture, None, None), "Draw the video frame")
        s.SDL_RenderPresent(self.renderer)

    def audio(self, p, frames):
        if frames:
            self._check(self.sdl.SDL_QueueAudio(self.device, p, frames * 4), "Queue stereo audio")
        return frames

    def events(self):
        while self.sdl.SDL_PollEvent(self.event):
            event = self.event.raw
            kind = int.from_bytes(event[:4], "little")
            if kind == 0x100 or (kind == 0x200 and event[12] == 14):
                return "quit"
            if kind == 0x300 and not event[13]:
                key = int.from_bytes(event[20:24], "little")
                if key in (27, ord("q")):
                    return "quit"
                if key in (32, ord("p")):
                    return "pause"
        return None

    def pause(self, paused):
        self.sdl.SDL_PauseAudioDevice(self.device, bool(paused))

    @property
    def queued_frames(self):
        return self.sdl.SDL_GetQueuedAudioSize(self.device) // 4

    def close(self):
        s = self.sdl
        if self.device:
            s.SDL_CloseAudioDevice(self.device)
            self.device = 0
        for attr, destroy in (("texture", s.SDL_DestroyTexture),
                              ("renderer", s.SDL_DestroyRenderer),
                              ("window", s.SDL_DestroyWindow)):
            value = getattr(self, attr)
            if value:
                destroy(value)
                setattr(self, attr, None)
        if self.started:
            s.SDL_Quit()
            self.started = False
