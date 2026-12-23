"""Settings and tissue constants for the dual-domain framework.

Values marked [T1], [T2], [F4] come from Table 1, Table 2 and Figure 4 of the
article.  Values marked [assumed] are not stated in the article and were chosen
for this implementation; change them here if other settings are required.
"""
from dataclasses import dataclass, asdict

# order of the integer labels used in every label map
BACKGROUND, ADIPOSE, NORMAL, FIBRO, SUSPICIOUS = range(5)
TISSUES = ["background", "adipose", "normal", "fibroglandular", "suspicious"]

#          background is the coupling medium [assumed]
EPS_R = [10.0, 5.5, 12.5, 35.0, 50.0]              # relative permittivity [F4]
SIGMA = [0.10, 0.08, 0.24, 0.72, 1.10]             # conductivity, S/m [F4]
MU_R = 1.0                                         # non-magnetic tissue
K_TH = [0.21, 0.21, 0.45, 0.48, 0.52]              # thermal conductivity, W/(m K) [T2]
RHO = [920.0, 920.0, 1050.0, 1050.0, 1080.0]       # density, kg/m^3 [T2]
ALPHA = [0.99e-7, 0.99e-7, 1.42e-7, 1.58e-7, 1.68e-7]  # diffusivity, m^2/s [T2]
T_INIT = [32.4, 32.4, 32.8, 33.1, 33.2]            # initial temperature, deg C [T1]
T_FINAL = [32.8, 32.8, 33.2, 33.6, 34.0]           # final temperature, deg C [T1]
Q_MET = [400.0, 400.0, 500.0, 700.0, 1200.0]       # metabolic heat, W/m^3 [assumed]
RHO_B, C_B, T_B = 1060.0, 3617.0, 37.0             # blood properties [assumed]


@dataclass
class Config:
    # grid and phantom
    n: int = 64                    # pixels per side [assumed]
    size: float = 0.20             # side of the computational domain, m [assumed]
    pml: int = 6                   # absorbing layer, pixels
    p_malignant: float = 0.40      # share of phantoms with a lesion (40/60 split)
    tumour_radius: tuple = (0.004, 0.010)   # m [assumed]
    prop_var: float = 0.05         # tissue heterogeneity, relative std [assumed]
    # microwave
    freq: float = 1.0e9            # Hz [assumed]
    n_tx: int = 8                  # [assumed]
    n_rx: int = 16                 # [assumed]
    ring: float = 0.075            # antenna ring radius, m [assumed]
    snr_db: float = 25.0           # scattering-measurement SNR [assumed]
    # thermography
    t_total: float = 600.0         # recording time, s [assumed]
    dt: float = 10.0               # s
    n_frames: int = 7
    netd: float = 0.03             # camera noise, deg C [assumed]
    # inverse problems (Eqs. 5 and 6)
    lam: float = 0.01
    beta: float = 0.005
    inv_iters: int = 150
    # data split and training
    n_samples: int = 1000
    n_train: int = 700
    n_val: int = 150
    epochs: int = 200
    batch: int = 20
    lr: float = 2e-3
    width: int = 20
    levels: int = 3
    modes: tuple = (16, 10, 6)     # retained Fourier modes per level
    gamma0: float = 0.60           # initial fusion weight, Eq. (9)
    w_phase: float = 1.0
    w_alpha: float = 1.0
    w_seg: float = 1.0
    w_phys: float = 0.05
    # decision rule for localization
    p_thr: float = 0.5
    min_pixels: int = 3
    max_dist_mm: float = 10.0
    seed: int = 2026

    @property
    def dx(self):
        return self.size / self.n

    def to_dict(self):
        return asdict(self)
