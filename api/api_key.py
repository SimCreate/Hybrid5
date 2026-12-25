"""Local Hybrid5 credential handling. The secret is never passed to worker processes."""
import os
from pathlib import Path
import stat

KEY_FILE = Path.home() / ".config" / "hybrid5" / "api-key"


def read_key():
    """Read only a private, regular, one-line key file. Safe with empty/missing files."""
    error = "Hybrid5 API key unavailable. Check ~/.config/hybrid5/api-key (owner only, mode 600)."
    try:
        directory = KEY_FILE.parent.lstat()
        if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid()
                or stat.S_IMODE(directory.st_mode) & 0o077):
            raise RuntimeError(error)
        fd = os.open(KEY_FILE, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) not in (0o400, 0o600) or not 0 < info.st_size <= 1025):
                raise RuntimeError(error)
            value = os.read(fd, 1026)
        finally:
            os.close(fd)
    except OSError:
        raise RuntimeError(error) from None
    key = value.removesuffix(b"\n")
    if (len(value) != info.st_size or not 1 <= len(key) <= 1024
            or not all(32 < byte < 127 for byte in key)):
        raise RuntimeError(error)
    return key


def auth_headers():
    return {"Authorization": "Bearer " + read_key().decode("ascii")}
