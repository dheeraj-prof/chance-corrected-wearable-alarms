"""
Phase 2 labels from the Source Data of Alavi et al. (2022): 84 positives with test date,
symptom date, device and published NightSignal alert day, joined with data coverage.
Output: 02_Data/processed/labels_phase2.csv
"""
import os

import paths  # noqa: F401  (creates the output folders)
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "02_Data", "raw")
XLSX = os.path.join(RAW, "41591_2021_1593_MOESM3_ESM.xlsx")
ZIP_PATH = os.path.join(RAW, "COVID-19-Phase2-Wearables.zip")
OUT = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase2.csv")
ROOT = "COVID-19-Phase2-Wearables"


def main():
    pos = pd.read_excel(XLSX, sheet_name="SourceData_COVID19_Positives")
    pos.columns = ["user", "test_date", "symptom_date", "study_mode", "device_reported"]
    pos = pos.dropna(subset=["user"])
    pos["user"] = pos["user"].astype(str).str.strip()
    for c in ["test_date", "symptom_date"]:
        pos[c] = pd.to_datetime(pos[c].replace("-", np.nan), errors="coerce")
    pos["event_date"] = pos["symptom_date"].fillna(pos["test_date"])
    pos["asymptomatic"] = pos["symptom_date"].isna()

    a = pd.read_excel(XLSX, sheet_name="SourceData_Fig4A_Presymp")
    b = pd.read_excel(XLSX, sheet_name="SourceData_Fig4B_Asymp")
    pub = pd.concat([a, b]).iloc[:, :2]
    pub.columns = ["user", "published_nightsignal_alert_day"]
    pub["user"] = pub["user"].astype(str).str.strip()
    pos = pos.merge(pub, on="user", how="left")

    zf = zipfile.ZipFile(ZIP_PATH)
    folders = {}
    for n in zf.namelist():
        parts = n.split("/")
        if len(parts) == 3 and parts[0] == ROOT and parts[2].endswith("_HR.csv"):
            folders[parts[1]] = n
    rows = []
    for _, r in pos.iterrows():
        name = folders.get(r["user"])
        info = {"user": r["user"], "hr_file": name}
        if name:
            # Fitbit files have no "device" column; HealthKit files do
            df = pd.read_csv(zf.open(name), usecols=lambda c: c in ("device", "datetime"))
            if "device" not in df.columns:
                df["device"] = "Fitbit"
            t = pd.to_datetime(df["datetime"], errors="coerce").dropna()
            hours = t.dt.floor("h").drop_duplicates()
            per_day = hours.dt.normalize().value_counts()
            good = per_day[per_day >= 12].index
            info.update(
                device_in_file=df["device"].mode().iat[0],
                hr_first=str(t.min().date()), hr_last=str(t.max().date()),
                good_days=int(good.size),
                good_days_before_event=int((good < r["event_date"]).sum()),
                data_covers_event=bool(t.min() <= r["event_date"] <= t.max()),
            )
        rows.append(info)
    out = pos.merge(pd.DataFrame(rows), on="user", how="left")
    out.to_csv(OUT, index=False)

    print("Positives in source data:", len(out))
    print("Found in zip:", out["hr_file"].notna().sum())
    print(out.groupby("device_reported")["user"].count().to_string())
    print("Asymptomatic:", int(out["asymptomatic"].sum()))
    ok = out[(out["data_covers_event"] == True) & (out["good_days_before_event"] >= 21)]
    print("Usable (covers event and >= 21 good baseline days):", len(ok))
    print(ok.groupby("device_reported")["user"].count().to_string())
    print("Phase 2 folders in zip:", len(folders), "-> without reported infection:",
          len(set(folders) - set(out["user"])))


if __name__ == "__main__":
    main()
