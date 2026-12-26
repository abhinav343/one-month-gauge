"""Download CAMELS-IND, check it, and build arrays with one row per catchment."""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


def download() -> None:
    if (C.DATA / "streamflow_timeseries").exists():
        return
    C.DATA.mkdir(parents=True, exist_ok=True)
    z = C.DATA / "camels_ind.zip"
    print("Downloading CAMELS-IND (178 MB) from Zenodo ...")
    urllib.request.urlretrieve(C.ZENODO, z)
    got = hashlib.md5(z.read_bytes()).hexdigest()
    if got != C.ZENODO_MD5:
        raise RuntimeError(f"checksum mismatch: {got}")
    with zipfile.ZipFile(z) as f:
        f.extractall(C.DATA)


@dataclass
class Rivers:
    ids: np.ndarray        # catchment ids (first digits = river system)
    system: np.ndarray     # CWC basin code
    fold: np.ndarray
    dates: pd.DatetimeIndex
    x: np.ndarray          # forcings [catchment, day, variable], original units
    q: np.ndarray          # observed runoff in mm/day, NaN where missing
    static: np.ndarray     # static attributes, original units
    static_names: list
    meta: pd.DataFrame

    def days(self, period) -> np.ndarray:
        return np.asarray((self.dates >= period[0]) & (self.dates <= period[1]))


def runoff_mm(q_m3s, area_km2):
    """Cubic metres per second over a catchment, as mm of water per day."""
    return np.asarray(q_m3s) * 86.4 / np.asarray(area_km2)


def impossible_flow(q, p) -> np.ndarray:
    """Days with over 30 mm of runoff and more than twice the last three days' rain."""
    p3 = p.copy()
    p3[:, 1:] += p[:, :-1]
    p3[:, 2:] += p[:, :-2]
    with np.errstate(invalid="ignore"):
        return (q > 30) & (q > 2 * p3)


def exclusion_reasons(meta, q, p, days_train, days_test) -> pd.Series:
    """Rules fixed before any model was scored (docs/design.md)."""
    why = pd.Series("", index=meta.index)
    ratio = meta.cwc_area / meta.ghi_area
    why[(ratio < 0.8) | (ratio > 1.25)] += "area mismatch;"
    ok = np.isfinite(q)
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = np.nansum(np.where(ok, q, 0), 1) / np.nansum(np.where(ok, p, 0), 1)
    why[rr > 1.0] += "more runoff than rain;"
    zero = np.array([np.mean(row[o] == 0) if o.any() else 1 for row, o in zip(q, ok)])
    why[zero > 0.9] += "almost always dry;"
    return why


def load() -> Rivers:
    download()
    names = ["name", "topo", "clim", "land", "soil", "geol", "anth"]
    a = pd.concat(
        [pd.read_csv(C.DATA / f"attributes_csv/camels_ind_{n}.csv").set_index("gauge_id") for n in names], axis=1
    )
    flow = pd.read_csv(C.DATA / "streamflow_timeseries/streamflow_observed.csv")
    dates = pd.DatetimeIndex(pd.to_datetime(flow[["year", "month", "day"]]))
    ids = np.array(sorted(a.index))
    a = a.loc[ids]
    q = runoff_mm(flow[[str(i) if str(i) in flow else f"{i:05d}" for i in ids]].to_numpy().T, a.ghi_area.to_numpy()[:, None])
    xs = []
    for i in ids:
        f = pd.read_csv(C.DATA / f"catchment_mean_forcings/{i:05d}.csv")
        f.columns = [c.split("(")[0] for c in f.columns]
        if len(f) != len(dates):
            raise ValueError(f"{i}: forcing and flow lengths differ")
        xs.append(f[C.FORCINGS].to_numpy(np.float32))
    x = np.stack(xs)
    q = q.astype(np.float32)
    q[impossible_flow(q, x[:, :, 0])] = np.nan

    r = Rivers(ids, ids // 1000, np.array([C.FOLDS[i // 1000] for i in ids]), dates, x, q, None, None, a)
    tr, te = r.days(C.TRAIN), r.days(C.TEST)
    p, pet = x[:, :, 0], x[:, :, C.FORCINGS.index("pet_gleam")]
    month = dates.month.to_numpy()
    monsoon = np.isin(month, [6, 7, 8, 9])
    clim = pd.DataFrame(
        {
            "log_area": np.log10(a.ghi_area.to_numpy()),
            # reservoir storage as mm of water over the catchment
            "log_storage": np.log10(1 + a.total_storage.fillna(0).to_numpy() / (a.ghi_area.to_numpy() * 1e3)),
            "p_mean_tr": p[:, tr].mean(1),
            "pet_mean_tr": pet[:, tr].mean(1),
            "aridity_tr": pet[:, tr].mean(1) / p[:, tr].mean(1),
            "monsoon_share_tr": p[:, tr & monsoon].sum(1) / p[:, tr].sum(1),
            "heavy_rain_freq_tr": (p[:, tr] > 20).mean(1),
        },
        index=a.index,
    )
    st = pd.concat([a[C.STATICS], clim], axis=1)
    r.static, r.static_names = st.to_numpy(np.float32), list(st.columns)
    why = exclusion_reasons(a, r.q, p, tr, te)
    r.meta = a.copy().assign(excluded=why, train_days=np.isfinite(r.q[:, tr]).sum(1), test_days=np.isfinite(r.q[:, te]).sum(1))
    keep = (why == "").to_numpy()
    return Rivers(ids[keep], r.system[keep], r.fold[keep], dates, x[keep], r.q[keep], r.static[keep], r.static_names, r.meta)
