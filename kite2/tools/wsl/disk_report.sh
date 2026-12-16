#!/usr/bin/env bash
# KITE2 disk düzeni raporu: ~/kite2_wsl altındaki her bölümün boyutu, ev dizinindeki
# KITE2 dışı klasörler ve WSL kök diskinin doluluğu. Hiçbir şeyi silmez.
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
echo "== $ENVROOT"
du -sh "$ENVROOT"/* 2>/dev/null | sort -h
echo "== $ENVROOT/cache"
du -sh "$ENVROOT"/cache/* 2>/dev/null | sort -h
echo "== $ENVROOT/work (en büyük 10)"
du -sh "$ENVROOT"/work/* 2>/dev/null | sort -h | tail -10
echo "== ev dizininde kite2_wsl dışındakiler"
du -sh "$HOME"/.[!.]* "$HOME"/* 2>/dev/null | grep -v "$ENVROOT" | sort -h
echo "== WSL kök diski"
df -h "$HOME" | tail -1
