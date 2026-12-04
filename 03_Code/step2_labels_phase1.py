"""
Phase 1 labels from Supplementary Tables 3 and 29 of Mishra et al. (2020), joined with
data coverage. Event date = symptom date, else diagnosis date.
Output: 02_Data/processed/labels_phase1.csv
"""
import os

import paths  # noqa: F401  (creates the output folders)
import re
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "02_Data", "raw")
XLSX = os.path.join(RAW, "41551_2020_640_MOESM3_ESM.xlsx")
ZIP_PATH = os.path.join(RAW, "COVID-19-Wearables.zip")
QUALITY = os.path.join(HERE, "..", "04_Results", "step1a_quality_phase1.csv")
OUT = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")


def first_date(cell):
    """Return the first date found in a cell like "[Timestamp('2024-08-14')]"."""
    found = re.findall(r"\d{4}-\d{2}-\d{2}", str(cell))
    return pd.Timestamp(found[0]) if found else pd.NaT


def all_dates(cell):
    return ";".join(re.findall(r"\d{4}-\d{2}-\d{2}", str(cell)))


def main():
    t3 = pd.read_excel(XLSX, sheet_name="SuppTable3_Fig2a_COVID-19", header=3)
    t3 = t3.dropna(subset=["ParticipantID"])
    lab = pd.DataFrame({
        "user": t3["ParticipantID"].astype(str).str.strip(),
        "group": t3["Category"].astype(str).str.strip(),
        "symptom_date": t3["Symptom_dates"].map(first_date),
        "diagnosis_date": t3["covid_diagnosis_dates"].map(first_date),
        "recovery_date": t3["recovery_dates"].map(first_date),
        "all_symptom_dates": t3["Symptom_dates"].map(all_dates),
    })
    lab["event_date"] = lab["symptom_date"].fillna(lab["diagnosis_date"])

    # Recording names in the zip, e.g. AA0HAI1_1 belongs to participant AA0HAI1
    q = pd.read_csv(QUALITY)
    q["participant"] = q["user"].str.replace(r"_\d+$", "", regex=True)
    merged = q.merge(lab, left_on="participant", right_on="user",
                     how="left", suffixes=("_rec", ""))
    # Supplementary Table 29 lists the group of ALL cases (incl. the healthy ones)
    t29 = pd.read_excel(XLSX, sheet_name="SuppTable29_AlarmFreqComparison", header=2)
    t29 = t29.iloc[:, :3].dropna()
    t29["ParticipantID"] = t29["ParticipantID"].astype(str).str.strip()
    cat_by_id = dict(zip(t29["ParticipantID"], t29["caseCategory"]))
    rate_by_id = dict(zip(t29["ParticipantID"], t29["alarmCount"]))
    merged["t29_category"] = [cat_by_id.get(r, cat_by_id.get(p)) for r, p in
                              zip(merged["user_rec"], merged["participant"])]
    # Original CuSum alarm count per 30 days, as published (useful as a reference)
    merged["published_cusum_alarms_per_30d"] = [rate_by_id.get(r, rate_by_id.get(p)) for r, p in
                                                 zip(merged["user_rec"], merged["participant"])]
    merged["group"] = merged["group"].fillna(
        merged["t29_category"].replace({"potential.healthy": "Healthy"})).fillna("UNKNOWN")

    # Good days before the event: count days with >= 16 h of HR before event_date
    zf = zipfile.ZipFile(ZIP_PATH)
    pre_days, covers_event = [], []
    for _, r in merged.iterrows():
        if pd.isna(r["event_date"]):
            pre_days.append(None); covers_event.append(None); continue
        name = f"COVID-19-Wearables/{r['user_rec']}_hr.csv"
        t = pd.to_datetime(pd.read_csv(zf.open(name), usecols=["datetime"])["datetime"])
        per_day = t.dt.floor("min").drop_duplicates().dt.normalize().value_counts()
        good = per_day[per_day >= 16 * 60].index
        pre_days.append(int((good < r["event_date"]).sum()))
        covers_event.append(bool(t.min() <= r["event_date"] <= t.max()))
    merged["good_days_before_event"] = pre_days
    merged["data_covers_event"] = covers_event

    cols = ["user_rec", "participant", "group", "symptom_date", "diagnosis_date",
            "recovery_date", "event_date", "all_symptom_dates", "hr_first", "hr_last",
            "hr_good_days", "good_days_before_event", "data_covers_event", "has_sleep",
            "t29_category", "published_cusum_alarms_per_30d"]
    merged[cols].to_csv(OUT, index=False)

    print("Recordings per group:")
    print(merged["group"].value_counts().to_string())
    ev = merged[merged["event_date"].notna()]
    print("\nRecordings with an event date:", len(ev))
    print(ev.groupby("group")[["data_covers_event"]].sum().to_string())
    ok = ev[(ev["data_covers_event"] == True) & (ev["good_days_before_event"] >= 21)]
    print("\nUsable events (data cover event AND >= 21 good baseline days):")
    print(ok["group"].value_counts().to_string())
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
