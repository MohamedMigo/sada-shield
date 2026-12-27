"""Read-only Windows Core Audio diagnostics for the local demo.

Query IMMDeviceEnumerator and IAudioEndpointVolume. No capture client is
activated. Never change mute, volume or browser permissions.
"""
import sys
from uuid import UUID

from pydantic import BaseModel, Field


class DefaultInput(BaseModel):
    muted: bool | None = None
    volume_percent: int | None = Field(default=None, ge=0, le=100)


def default_input():
    if sys.platform != "win32":
        return DefaultInput()
    try:
        return _read_endpoint()
    except (OSError, ValueError, AttributeError):
        # No Windows audio service, different COM apartment or no active input.
        return DefaultInput()


def _read_endpoint():
    import ctypes as c
    from ctypes import wintypes as w
    ole = c.OleDLL("ole32")
    ptr = c.c_void_p

    def guid(value):
        return c.create_string_buffer(UUID(value).bytes_le)

    def method(obj, index, *types, result=c.HRESULT):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        return c.WINFUNCTYPE(result, ptr, *types)(table[index])

    enum, device, volume = ptr(), ptr(), ptr()
    ole.CoInitializeEx(None, 0)  # multithreaded COM on a worker thread
    try:
        ole.CoCreateInstance(guid("BCDE0395-E52F-467C-8E3D-C4579291692E"), None, 1,
                             guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), c.byref(enum))
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(eCapture, eConsole)
        method(enum, 4, c.c_int, c.c_int, ptr)(enum, 1, 0, c.byref(device))
        # IMMDevice::Activate(IID_IAudioEndpointVolume)
        method(device, 3, ptr, w.DWORD, ptr, ptr)(
            device, guid("5CDF2C82-841E-4546-9722-0CF74078229A"), 23, None, c.byref(volume))
        muted, level = w.BOOL(), c.c_float()
        method(volume, 15, ptr)(volume, c.byref(muted))  # GetMute
        method(volume, 9, ptr)(volume, c.byref(level))  # GetMasterVolumeLevelScalar
        return DefaultInput(muted=bool(muted.value), volume_percent=round(level.value * 100))
    finally:
        for obj in (volume, device, enum):
            if obj:
                method(obj, 2, result=w.ULONG)(obj)  # IUnknown::Release
        ole.CoUninitialize()


if __name__ == "__main__":
    print(default_input().model_dump_json())
