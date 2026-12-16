"""Kodlu KITE hataları (Görev 4 ve 5 incelemesi, 04.10.2026).

Vaka düzeyinde beklenen ve kodla kaydedilen başarısızlıklar (`E_NO_FIT`, `E_TORS_PARAMS`, `E_SYMMETRY`) bu sınıfla
atılır; docking yalnız bunları yakalar ve paydada kalan başarısızlık olarak yazar. Diğer her istisna (programlama
hatası, bozuk girdi) yüksek sesle düşer. ValueError alt sınıfıdır (eski çağıranlarla uyum).
"""


class KiteError(ValueError):
    def __init__(self, code, msg):
        super().__init__(f"{code}: {msg}")
        self.code = code
