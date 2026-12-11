"""macOS integration without pyobjc: give the app its name in the menu bar.

A Python app that is not an .app bundle shows up as "Python" in the macOS
menu bar (the name comes from the main bundle's CFBundleName). Setting that
key in the bundle's info dictionary before QApplication is created makes it
"astroreduce" instead. Done through the Objective-C runtime with ctypes; if
anything is unexpected (another OS, an immutable dictionary) it does nothing.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys

_VP = ctypes.c_void_p


def _runtime():
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
    objc.objc_getClass.restype = _VP
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = _VP
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    return objc


def _send(objc, restype, receiver, selector: bytes, *args):
    """objc_msgSend with a fixed prototype per call (needed on arm64)."""
    send = ctypes.CFUNCTYPE(restype, _VP, _VP, *[type(a) for a in args])(
        ctypes.cast(objc.objc_msgSend, _VP).value
    )
    return send(receiver, objc.sel_registerName(selector), *args)


def _nsstring(objc, text: str):
    return _send(objc, _VP, objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", ctypes.c_char_p(text.encode()))


def bundle_name() -> str | None:
    """The main bundle's CFBundleName (what the menu bar shows)."""
    if sys.platform != "darwin":
        return None
    objc = _runtime()
    bundle = _send(objc, _VP, objc.objc_getClass(b"NSBundle"), b"mainBundle")
    info = _send(objc, _VP, bundle, b"infoDictionary")
    value = _send(objc, _VP, info, b"objectForKey:", _VP(_nsstring(objc, "CFBundleName")))
    if not value:
        return None
    return _send(objc, ctypes.c_char_p, value, b"UTF8String").decode()


def set_app_name(name: str) -> bool:
    """Show `name` in the macOS menu bar. Call before QApplication exists.
    Returns True if the name was set."""
    if sys.platform != "darwin":
        return False
    try:
        objc = _runtime()
        bundle = _send(objc, _VP, objc.objc_getClass(b"NSBundle"), b"mainBundle")
        info = _send(objc, _VP, bundle, b"infoDictionary")
        if not info:
            return False
        settable = _send(objc, ctypes.c_bool, info, b"respondsToSelector:", _VP(objc.sel_registerName(b"setObject:forKey:")))
        if not settable:
            return False
        value, key = _nsstring(objc, name), _nsstring(objc, "CFBundleName")
        _send(objc, None, info, b"setObject:forKey:", _VP(value), _VP(key))
        return True
    except Exception:
        return False
