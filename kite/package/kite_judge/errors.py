"""Paket hata türü (yalnız standart kütüphane). Kodlar: E_ASSET, E_CCD_CONFLICT, E_SHA, E_EXISTS, E_INPUT, E_STEREO, E_NOT_PREPARED, E_LOCKED."""


class PackageError(Exception):
    def __init__(self, code, message=""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
