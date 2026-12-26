"""Every choice that defines the experiment, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
RES = ROOT / "results"
FIG = ROOT / "figures"

ZENODO = "https://zenodo.org/api/records/14999580/files/CAMELS_IND_Catchments_Streamflow_Sufficient.zip/content"
ZENODO_MD5 = "3993c25ba7d7b86df0541de91e094f39"

# Water years run from 1 June, when the monsoon arrives.
TRAIN = ("1981-06-01", "2004-05-31")   # donor rivers only
CAMPAIGN = ("2004-06-01", "2007-05-31")  # temporary gauge on the target river
TEST = ("2007-06-01", "2018-05-31")    # scoring on the target river

FORCINGS = ["prcp", "tmax", "tmin", "srad_sw", "wind", "rel_hum", "pet_gleam"]
# Nothing here is computed from streamflow. Climate averages are recomputed
# from the training years only (see data.py).
STATICS = [
    "elev_mean", "slope_mean", "dpsbar", "trees_frac", "crops_frac", "built_area_frac",
    "lai_mean", "soil_depth", "sand_frac_top", "clay_frac_top", "soil_awc_top",
    "soil_conductivity_top", "wtd", "geol_porosity", "geol_permeability",
]

# River systems (CWC basin codes) grouped into 5 folds of similar size. Catchments
# in one system can be nested, so a system is never split across folds.
FOLDS = {3: 0, 4: 1, 15: 2, 17: 2, 10: 2, 5: 3, 8: 3, 14: 3, 12: 4, 13: 4, 9: 4, 7: 2, 6: 3, 11: 3, 16: 4}
N_FOLDS = 5

HIDDEN = 96
WARMUP = 270
CHUNK = 365
BATCH = 32
DROPOUT = 0.2
LR = [(0, 1e-3), (10, 5e-4), (20, 1e-4)]
EPOCHS = 25
