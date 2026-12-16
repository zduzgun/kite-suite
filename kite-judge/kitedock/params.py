"""ChemPLP sabitleri (Korb, Stützle, Exner. J Chem Inf Model 2009;49:84-96).

Uzunluklar Å, skorlar keyfi birim (a.u.). Kaynakta olmayan değerler SOURCE_GAP ile işaretlidir.
"""

# Tablo 3: PLP mesafe parametreleri (A, B, C, D) [Å]. E ilgili w_plp_* ağırlığıdır, F = PLP_F.
PLP = {
    "hbond": (2.3, 2.6, 3.1, 3.4),
    "metal": (1.4, 2.2, 2.6, 2.8),
    "buried": (3.4, 3.6, 4.5, 5.5),
    "nonpolar": (3.4, 3.6, 4.5, 5.5),
}
PLP_F = 20.0  # Tablo 3, F sütunu (tüm plp etkileşimleri)

# Tablo 3: itici potansiyel (A, B) [Å]; C = 0,1 * w_plp_rep, D = 20 * w_plp_rep.
REP = (3.2, 5.0)

# Tablo 6, model M5 (ADR-R06-2: verimize bakılmadan önceden kaydedildi).
M5 = dict(
    w_plp_hb=-0.5,
    w_plp_met=-0.5,
    w_plp_bur=-0.1,
    w_plp_nonp=-0.4,
    w_plp_rep=1.0,
    w_tors=2.0,
    w_hb=-3.0,
    w_hb_ch=2.0,
    w_met=-6.0,
    w_met_ch=2.0,
    w_hb_cho=-3.0,
)

# Ligand iç çakışma (denklem 7, metin): tüm çakışma ağırlıkları w = 50, w_clash = 1,0.
CLASH_W = 50.0
W_CLASH = 1.0

# c_site (denklem 18 ve metin): bağlanma bölgesi dışındaki her ağır atom için bir kez eklenen sabit.
SITE_CONST = 50.0

# Izgara (metin, "Scoring Function Evaluation"): PLP potansiyelleri 0,3 Å çözünürlüklü ızgarada.
GRID_SPACING = 0.3
# SOURCE_GAP: ızgara kutunun her yanından 2,0 Å taşar; kaynak küre tanımlı bölge kullanır, pay vermez.
GRID_PAD = 2.0
