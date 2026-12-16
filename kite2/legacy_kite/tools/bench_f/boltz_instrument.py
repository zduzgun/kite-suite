"""Future Boltz CLI wrapper: peaks only, no prediction values are inspected."""
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import sys


def deny_network():
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("E_OFFLINE_GUARD")
    lib = ctypes.CDLL(name, use_errno=True)
    class ArgCmp(ctypes.Structure):
        _fields_ = [("arg",ctypes.c_uint),("op",ctypes.c_int),("datum_a",ctypes.c_uint64),("datum_b",ctypes.c_uint64)]
    lib.seccomp_init.argtypes=[ctypes.c_uint32]
    lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(ArgCmp)]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("E_OFFLINE_GUARD")
    try:
        for syscall in (b"socket",b"socketpair"):
            number=lib.seccomp_syscall_resolve_name(syscall)
            for family in (2,10):
                cmp=ArgCmp(0,4,family,0)
                if number<0 or lib.seccomp_rule_add_array(ctx,0x00050001,number,1,ctypes.byref(cmp)):
                    raise RuntimeError("E_OFFLINE_GUARD")
        if lib.seccomp_load(ctx):
            raise RuntimeError("E_OFFLINE_GUARD")
    finally:
        lib.seccomp_release(ctx)


def main():
    if os.environ.get("BOLTZ_OFFLINE") == "1":
        deny_network()
    import torch
    from boltz.main import cli
    receipt = Path(sys.argv[1])
    torch.cuda.reset_peak_memory_stats()
    try:
        cli(args=sys.argv[2:])
    finally:
        torch.cuda.synchronize()
        with receipt.open("x") as f:
            json.dump(dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),
                           measurement="PyTorch CUDA allocator peaks; no prediction values read"),f,indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
