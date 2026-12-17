#!/usr/bin/env bash
set -euo pipefail

args=()
for arg in "$@"; do
    case "$arg" in
        --target=x86_64-pc-windows-gnu|*dllcrt2.o|*crt2.o|*crtbegin.o|*crtend.o|-lgcc_eh|-lgcc|-l:libpthread.a|-nodefaultlibs|-Wl,-Bdynamic|-Wl,-Bstatic|-lmsvcrt|-lmingwex|-lmingw32) ;;
        *) args+=("$arg") ;;
    esac
done
exec "${KITE_ZIG:-zig}" cc -target x86_64-windows-gnu "${args[@]}" -lunwind
