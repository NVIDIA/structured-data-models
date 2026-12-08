# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the storm_outages dataset from public sources.

A row is a US county at a moment: when a severe thunderstorm or tornado
warning is issued (each warned county plus an unwarned county of the same
state, nearest in size) or at a quiet hour. The target counts the county's
electricity customers newly without power within the next six hours. Train
rows date from March 2024 to May 2025 and carry no text. Test rows date from
June 2025 on, and each test event has a text: the warning as issued with its
counties' names withheld plus nearby storm reports, or a statement that no
warning is in effect. Warnings are sampled before any outage is read.

Writes ``table.csv`` and ``descriptions.json`` to ``--out``, caching the
raw downloads (several GB) in ``--raw-dir``.
"""

import argparse
import concurrent.futures
import csv
import http.client
import json
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

# SOURCES:
# - If a site is removed or changes format, replace its URL here and
#   the parser that reads it.

# Figshare (ndownloader.figshare.com):
# the EAGLE-I dataset from Oak Ridge National Laboratory, hosting 15-minute
# customers-without-power counts per county (the target) and MCC.csv, the
# modeled customer count per county.
FIGSHARE_FILES = {  # EAGLE-I's figshare file IDs, version 4:
    "eaglei_outages_2024.csv": 53581661,
    "eaglei_outages_2025.csv": 62164877,
    "MCC.csv": 42547708,
}
FIGSHARE_DOWNLOAD = "https://ndownloader.figshare.com/files/{file_id}"

# IEM (mesonet.agron.iastate.edu):
# Iowa State's archive of National Weather Service products. It gives the
# severe thunderstorm and tornado warnings (time, counties) and the text
# of each warning as issued.
IEM_WARNINGS = (
    "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
    "?accept=csv&sts={sts}T00:00Z&ets={ets}T00:00Z&wfo=ALL&phenomena=SV,TO"
    "&significance=W&limit0=yes"
)
IEM_TEXT = "https://mesonet.agron.iastate.edu/api/1/nwstext/{product_id}"

# SPC (www.spc.noaa.gov):
# NOAA's Storm Prediction Center, whose daily storm reports feed the test
# event texts.
SPC_REPORTS = (
    "https://www.spc.noaa.gov/climo/reports/{yymmdd}_rpts_filtered.csv"
)

# Census (www2.census.gov):
# county populations (2020-2024 estimates) and the Gazetteer of county land
# areas and centroids, the static county attributes in the table.
CENSUS_POPULATION = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/"
    "counties/totals/co-est2024-alldata.csv"
)
CENSUS_GAZETTEER = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2024_Gazetteer/2024_Gaz_counties_national.zip"
)
USER_AGENT = "structured-data-models-example/1.0"

EPOCH = datetime(2024, 1, 1)  # Slot 0; every time is UTC.
SLOT = timedelta(minutes=15)
SLOTS_PER_DAY = 96
HORIZON_SLOTS = 24  # Six hours.
TRAIN_START = datetime(2024, 3, 1)  # Two months of outage history before.
TRAIN_END = datetime(2025, 5, 31)  # Train outcomes end before the test.
TEST_START = datetime(2025, 6, 1)
TRAIN_WARNINGS = 3_600
TEST_EVENT_ROWS = 800  # Warned and control rows; quiet rows come on top.
QUIET_SHARE = 0.25  # Quiet rows relative to warned rows.
QUIET_COUNTIES_PER_EVENT = 4
QUIET_CLEAR_HOURS = 12
MIN_CUSTOMERS = 2_000
MIN_TRACKED_DAYS = 30  # Days with any outage reading over the two years.
MINOR_CUSTOMERS = 100
MAJOR_CUSTOMERS = 1_000
REPORT_HOURS = 3
REPORT_RADIUS_KM = 150.0
MAX_REPORTS = 12
SEED = 2025

STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08",
    "CT": "09", "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15",
    "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21",
    "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27",
    "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
    "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39",
    "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46",
    "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53",
    "WV": "54", "WI": "55", "WY": "56",
}  # fmt: skip

TARGET = "outage_next_6h"
METADATA_COLUMNS = ["event_id", "county_fips", "split", "origin_utc"]

DESCRIPTION = (
    "Counties of the United States at given moments, described by their "
    "size and by their electricity outage record up to that moment, as "
    "tracked by DOE's EAGLE-I feed of utility outage maps. Train rows are "
    "moments from March 2024 through May 2025; test rows are moments from "
    "June 2025 on, grouped into events, and each event's text describes the "
    "weather situation at that moment. The text never names the counties of "
    "the event. For each county, use the places, coordinates and storm "
    "motion in the text together with what you know of the state's "
    "geography to judge whether it lies in the area described, then predict "
    "how many of its electricity customers will be newly without power "
    "during the next six hours: none (fewer than 100), minor (100 to 1,000), "
    "or major (more than 1,000)."
)
COLUMN_DESCRIPTIONS = {
    "county": "County name and state.",
    "state": "Two-letter state abbreviation.",
    "customers": "Electricity customers in the county, EAGLE-I modeled count.",
    "population": "Resident population, Census 2024 estimate.",
    "land_area_sqmi": "Land area, in square miles.",
    "customers_out_now": "Customers without power at the origin.",
    "customers_out_max_prior_24h": (
        "Peak customers without power during the 24 hours before the origin."
    ),
    "prior_30d_max_outage_share": (
        "Largest share of customers without power at any time in the 30 "
        "days before the origin."
    ),
    "prior_30d_hours_over_1pct": (
        "Hours in the 30 days before the origin with more than 1 percent of "
        "customers out."
    ),
    "history_days": (
        "Days of outage history available before the origin, at most 365."
    ),
    "history_warnings": (
        "Severe thunderstorm and tornado warnings covering the county in the "
        "year before the origin."
    ),
    "history_outage_rate": (
        "Fraction of those past warnings followed within six hours by more "
        "than 1 percent of customers newly out."
    ),
    "history_max_outage_share": (
        "Largest share of customers newly out within six hours of any of "
        "those past warnings."
    ),
    "hour_utc": "Origin clock hour, UTC, 0 to 23.",
    "month": "Calendar month of the origin.",
    "weekday": "Day of week of the origin, Monday=0.",
    TARGET: (
        "Customers newly without power within six hours of the origin: none "
        "(under 100), minor (100 to 1,000), or major (over 1,000)."
    ),
}
CLASS_DESCRIPTIONS = {
    "none": "fewer than 100 customers newly out within six hours",
    "minor": "100 to 1,000 customers newly out within six hours",
    "major": "more than 1,000 customers newly out within six hours",
}
FEATURES = [column for column in COLUMN_DESCRIPTIONS if column != TARGET]

# The text must not name a county of its own rows. The warning's own list of
# counties is cut by its fixed format. Every other county mention is withheld
# by edits curated per event text against the Census county list, which
# `storm_outages_withheld_counties.json` holds together with the mentions of a
# county's name that stay because they name a place (the city of Denton, not
# Denton County).
WITHHELD = Path(__file__).with_name("storm_outages_withheld_counties.json")
WARNING_FOR_BLOCK = re.compile(
    r"(\* (?:Severe Thunderstorm|Tornado) Warning for\.\.\.\n)"
    r"(?:[ \t]+\S.*\n)+"
)


def slot_of(time: datetime) -> int:
    return int((time - EPOCH) / SLOT)


def download(url: str, path: Path, attempts: int = 5) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with (
                urllib.request.urlopen(request, timeout=180) as response,
                path.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            print(f"Downloaded {url}", flush=True)
            return
        except urllib.error.HTTPError as e:
            path.unlink(missing_ok=True)
            if e.code == 404:  # Not archived, so retrying does not help.
                raise FileNotFoundError(url) from e
            print(f"Attempt {attempt} failed for {url}: {e}", flush=True)
        except (OSError, http.client.HTTPException) as e:
            path.unlink(missing_ok=True)
            print(f"Attempt {attempt} failed for {url}: {e}", flush=True)
        time.sleep(3 * attempt)
    raise RuntimeError(f"Could not download {url}")


def download_figshare(file_id: int, path: Path, parts: int = 4) -> None:
    # Figshare throttles single connections, so fetch byte ranges in parallel.
    if path.exists() and path.stat().st_size > 0:
        return
    url = FIGSHARE_DOWNLOAD.format(file_id=file_id)
    head = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(head, timeout=60) as response:
        total = int(response.headers["Content-Range"].split("/")[-1])
    step = (total + parts - 1) // parts
    path.parent.mkdir(parents=True, exist_ok=True)

    def fetch(index: int) -> None:
        start, stop = index * step, min((index + 1) * step, total) - 1
        part = path.with_suffix(f".part{index}")
        for attempt in range(1, 9):
            have = part.stat().st_size if part.exists() else 0
            if have >= stop - start + 1:
                return
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Range": f"bytes={start + have}-{stop}",
                },
            )
            try:
                with (
                    urllib.request.urlopen(request, timeout=600) as response,
                    part.open("ab") as out,
                ):
                    shutil.copyfileobj(response, out, length=1 << 20)
            except (OSError, http.client.HTTPException) as e:
                print(f"Part {index}, attempt {attempt}: {e}", flush=True)
                time.sleep(2 * attempt)
        raise RuntimeError(f"Part {index} of {path.name} is incomplete")

    print(f"Downloading {path.name} ({total / 1e6:.0f} MB)", flush=True)
    with concurrent.futures.ThreadPoolExecutor(parts) as pool:
        list(pool.map(fetch, range(parts)))
    with path.open("wb") as out:
        for index in range(parts):
            part = path.with_suffix(f".part{index}")
            with part.open("rb") as src:
                shutil.copyfileobj(src, out, length=1 << 20)
            part.unlink()
    if path.stat().st_size != total:
        raise RuntimeError(f"{path.name} has {path.stat().st_size} bytes")


def fetch_sources(raw: Path) -> None:
    for name, file_id in FIGSHARE_FILES.items():
        if name == "MCC.csv":
            download(
                FIGSHARE_DOWNLOAD.format(file_id=file_id),
                raw / "eaglei" / name,
            )
        else:
            download_figshare(file_id, raw / "eaglei" / name)
    download(CENSUS_POPULATION, raw / "census" / "co-est2024-alldata.csv")
    download(
        CENSUS_GAZETTEER, raw / "census" / "2024_Gaz_counties_national.zip"
    )
    for start in pd.date_range("2024-01-01", "2025-12-01", freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        download(
            IEM_WARNINGS.format(
                sts=f"{start:%Y-%m-%d}", ets=f"{end:%Y-%m-%d}"
            ),
            raw / "iem" / f"warnings_{start:%Y-%m}.csv",
        )
    for day in pd.date_range("2025-01-01", "2025-12-31"):
        download(
            SPC_REPORTS.format(yymmdd=f"{day:%y%m%d}"),
            raw / "spc" / f"{day:%y%m%d}_rpts_filtered.csv",
        )


def load_counties(raw: Path) -> pd.DataFrame:
    """Name, state, customers, population, land area and centroid."""
    zip_path = raw / "census" / "2024_Gaz_counties_national.zip"
    with (
        zipfile.ZipFile(zip_path) as archive,
        archive.open("2024_Gaz_counties_national.txt") as file,
    ):
        gazetteer = pd.read_csv(file, sep="\t", dtype={"GEOID": str})
    gazetteer.columns = [c.strip() for c in gazetteer.columns]
    counties = pd.DataFrame(
        {
            "county_fips": gazetteer["GEOID"],
            "county": gazetteer["NAME"].str.strip()
            + ", "
            + gazetteer["USPS"].str.strip(),
            "state": gazetteer["USPS"].str.strip(),
            "land_area_sqmi": gazetteer["ALAND_SQMI"].astype(float),
            "lat": gazetteer["INTPTLAT"].astype(float),
            "lon": gazetteer["INTPTLONG"].astype(float),
        }
    ).set_index("county_fips")
    population = pd.read_csv(
        raw / "census" / "co-est2024-alldata.csv",
        encoding="latin-1",
        usecols=["STATE", "COUNTY", "POPESTIMATE2024"],
    )
    population = population[population["COUNTY"] != 0]
    state = population["STATE"].astype(str).str.zfill(2)
    population.index = state + population["COUNTY"].astype(str).str.zfill(3)
    counties["population"] = population["POPESTIMATE2024"].astype(float)
    mcc = pd.read_csv(raw / "eaglei" / "MCC.csv", encoding="utf-8-sig")
    mcc.columns = [c.strip() for c in mcc.columns]
    mcc.index = mcc["County_FIPS"].astype(str).str.zfill(5)
    counties["customers"] = mcc["Customers"].astype(float)
    counties = counties.dropna(subset=["population", "customers"])
    return counties[counties["state"].isin(list(STATE_FIPS))]


def load_outages(raw: Path, counties: pd.DataFrame) -> np.ndarray:
    """Customers out per county and 15-minute slot over both years."""
    cache = raw / "cache" / "outages_15min.npy"
    if cache.exists():
        outages = np.load(cache)
        if outages.shape[0] == len(counties):
            return outages
    num_slots = slot_of(datetime(2026, 1, 1))
    outages = np.zeros((len(counties), num_slots), dtype=np.uint32)
    row_of = {fips: i for i, fips in enumerate(counties.index)}
    for year in (2024, 2025):
        print(f"Reading the {year} outages", flush=True)
        reader = pacsv.open_csv(
            raw / "eaglei" / f"eaglei_outages_{year}.csv",
            read_options=pacsv.ReadOptions(block_size=64 << 20),
        )
        for batch in reader:
            frame = batch.to_pandas()
            frame.columns = [c.strip().lower() for c in frame.columns]
            rows = frame["fips_code"].astype(str).str.zfill(5).map(row_of)
            slots = (
                pd.to_datetime(frame["run_start_time"], errors="coerce")
                - EPOCH
            ) // SLOT
            out = pd.to_numeric(frame["customers_out"], errors="coerce")
            keep = rows.notna() & slots.notna() & out.notna()
            keep &= (slots >= 0) & (slots < num_slots)
            cells = (
                pd.DataFrame(
                    {
                        "r": rows[keep].astype(int),
                        "s": slots[keep].astype(int),
                        "v": out[keep],
                    }
                )
                .groupby(["r", "s"], as_index=False)["v"]
                .max()
            )
            r, s = cells["r"].to_numpy(), cells["s"].to_numpy()
            v = cells["v"].to_numpy(dtype=np.uint32)
            outages[r, s] = np.maximum(outages[r, s], v)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, outages)
    return outages


def load_warnings(raw: Path) -> pd.DataFrame:
    """Issue time, product ID and warned counties of each warning."""
    w = pd.concat(
        [
            pd.read_csv(path, low_memory=False)
            for path in sorted((raw / "iem").glob("warnings_*.csv"))
        ],
        ignore_index=True,
    )
    w = w[w["phenomena"].isin(["SV", "TO"]) & (w["significance"] == "W")]
    key = ["wfo", "phenomena", "eventid", "vtec_year"]
    polygons = w[w["gtype"] == "P"].drop_duplicates(key)[
        [*key, "utc_issue", "product_id"]
    ]
    county_rows = w[(w["gtype"] == "C") & w["ugc"].str[2].eq("C")].copy()
    county_rows["county_fips"] = (
        county_rows["ugc"].str[:2].map(STATE_FIPS) + county_rows["ugc"].str[3:]
    )
    county_rows = county_rows.dropna(subset=["county_fips"])
    warned = (
        county_rows.groupby(key)["county_fips"]
        .agg(lambda s: sorted(set(s)))
        .rename("fips")
        .reset_index()
    )
    events = polygons.merge(warned, on=key, how="inner")
    events["utc_issue"] = pd.to_datetime(events["utc_issue"])
    events["slot"] = ((events["utc_issue"] - EPOCH) // SLOT).astype(int)
    events["event_id"] = (
        "nws_"
        + events["wfo"]
        + "_"
        + events["phenomena"]
        + "_"
        + events["vtec_year"].astype(str)
        + "_"
        + events["eventid"].astype(int).astype(str).str.zfill(4)
    )
    return events.sort_values("utc_issue").reset_index(drop=True)


class OutageRecord:
    """Counties, their outages and the warnings covering them, by slot."""

    def __init__(
        self,
        counties: pd.DataFrame,
        outages: np.ndarray,
        events: pd.DataFrame,
    ) -> None:
        self.counties = counties
        self.outages = outages
        self.row_of = {fips: i for i, fips in enumerate(counties.index)}
        self.customers = counties["customers"].to_numpy()
        # Slots within six hours of a warning, where no control may sit:
        self.near_warning = np.zeros(outages.shape, dtype=bool)
        # The (slot, response share) of every warning covering a county:
        self.history: dict[int, list[tuple[int, float]]] = {
            i: [] for i in range(len(counties))
        }
        for event in events.itertuples():
            lo = max(0, event.slot - HORIZON_SLOTS)
            hi = min(outages.shape[1], event.slot + HORIZON_SLOTS + 1)
            for fips in event.fips:
                i = self.row_of.get(fips)
                if i is None:
                    continue
                self.near_warning[i, lo:hi] = True
                self.history[i].append(
                    (
                        event.slot,
                        self.response(i, event.slot) / self.customers[i],
                    )
                )
        for history in self.history.values():
            history.sort()
        daily = outages.reshape(len(counties), -1, SLOTS_PER_DAY).max(axis=2)
        tracked_days = (daily > 0).sum(axis=1)
        self.eligible = (tracked_days >= MIN_TRACKED_DAYS) & (
            self.customers >= MIN_CUSTOMERS
        )

    def warned_rows(self, event: Any) -> list[int]:
        rows = [self.row_of[f] for f in event.fips if f in self.row_of]
        return [i for i in rows if self.eligible[i]]

    def response(self, i: int, slot: int) -> float:
        """Customers newly out within six hours of ``slot``."""
        before = float(self.outages[i, slot - 1])
        after = float(self.outages[i, slot : slot + HORIZON_SLOTS].max())
        return max(0.0, after - before)

    def label(self, i: int, slot: int) -> str:
        newly_out = self.response(i, slot)
        if newly_out > MAJOR_CUSTOMERS:
            return "major"
        return "minor" if newly_out >= MINOR_CUSTOMERS else "none"

    def row(self, i: int, slot: int, event_id: str, split: str) -> dict:
        county = self.counties.iloc[i]
        origin = EPOCH + slot * SLOT
        customers = self.customers[i]
        start = max(0, slot - 30 * SLOTS_PER_DAY)
        last_30d = self.outages[i, start:slot] / customers
        year_start = slot - 365 * SLOTS_PER_DAY
        past = [
            share
            for s, share in self.history[i]
            if year_start <= s < slot - HORIZON_SLOTS
        ]
        rate = (
            float(np.mean([share > 0.01 for share in past])) if past else 0.0
        )
        return {
            "event_id": event_id,
            "county_fips": self.counties.index[i],
            "split": split,
            "origin_utc": origin.isoformat(),
            "county": county["county"],
            "state": county["state"],
            "customers": int(customers),
            "population": int(county["population"]),
            "land_area_sqmi": round(float(county["land_area_sqmi"]), 1),
            "customers_out_now": int(self.outages[i, slot - 1]),
            "customers_out_max_prior_24h": int(
                self.outages[i, max(0, slot - SLOTS_PER_DAY) : slot].max()
            ),
            "prior_30d_max_outage_share": round(
                float(last_30d.max()) if len(last_30d) else 0.0, 6
            ),
            "prior_30d_hours_over_1pct": round(
                float((last_30d > 0.01).sum()) / 4.0, 2
            ),
            "history_days": int(min(365, slot // SLOTS_PER_DAY)),
            "history_warnings": len(past),
            "history_outage_rate": round(rate, 4),
            "history_max_outage_share": round(max(past) if past else 0.0, 6),
            "hour_utc": origin.hour,
            "month": origin.month,
            "weekday": origin.weekday(),
            TARGET: self.label(i, slot),
        }

    def controls(self, warned: list[int], slot: int) -> list[int]:
        """Per warned county, the unwarned one of its state nearest in size."""
        chosen: list[int] = []
        taken = set(warned)
        for i in warned:
            state = self.counties.iloc[i]["state"]
            in_state = (self.counties["state"] == state).to_numpy()
            pool = [
                j
                for j in np.flatnonzero(in_state & self.eligible)
                if j not in taken and not self.near_warning[j, slot]
            ]
            pool.sort(
                key=lambda j: abs(
                    np.log(self.customers[j]) - np.log(self.customers[i])
                )
            )
            for j in pool[:1]:
                chosen.append(int(j))
                taken.add(int(j))
        return chosen


def train_rows(
    events: pd.DataFrame,
    record: OutageRecord,
    rng: np.random.Generator,
) -> list[dict]:
    """A random sample of the train window's warnings and their controls."""
    window = events[
        (events["utc_issue"] >= TRAIN_START)
        & (events["utc_issue"] < TRAIN_END)
    ]
    picks = rng.choice(
        len(window),
        size=min(TRAIN_WARNINGS, len(window)),
        replace=False,
    )
    rows = []
    for event in window.iloc[sorted(picks)].itertuples():
        warned = record.warned_rows(event)
        for i in warned + record.controls(warned, event.slot):
            rows.append(record.row(i, event.slot, event.event_id, "train"))
    return rows


def candidate_warnings(
    events: pd.DataFrame,
    record: OutageRecord,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """The test period's warnings with a text and an eligible county."""
    candidates = events[
        (events["utc_issue"] >= TEST_START) & events["product_id"].notna()
    ].copy()
    candidates["warned_rows"] = [
        record.warned_rows(event) for event in candidates.itertuples()
    ]
    candidates = candidates[candidates["warned_rows"].map(len) >= 1]
    return candidates.iloc[rng.permutation(len(candidates))]


def quiet_groups(
    record: OutageRecord,
    start: int,
    end: int,
    num_groups: int,
    rng: np.random.Generator,
) -> list[tuple[int, list[int]]]:
    """Random hours and states with counties under no warning nearby."""
    lo, hi = start, end - HORIZON_SLOTS
    clear = QUIET_CLEAR_HOURS * 4
    eligible_states = record.counties["state"][record.eligible]
    states = sorted(set(eligible_states))
    groups: list[tuple[int, list[int]]] = []
    seen: set[tuple[int, str]] = set()
    while len(groups) < num_groups:
        slot = int(rng.integers(lo, hi)) // 4 * 4  # On the hour.
        state = states[int(rng.integers(len(states)))]
        if (slot, state) in seen:
            continue
        in_state = (record.counties["state"] == state).to_numpy()
        quiet = [
            int(j)
            for j in np.flatnonzero(in_state & record.eligible)
            if not record.near_warning[
                j, max(0, slot - clear) : slot + clear + 1
            ].any()
        ]
        if len(quiet) < QUIET_COUNTIES_PER_EVENT:
            continue
        picks = rng.choice(quiet, size=QUIET_COUNTIES_PER_EVENT, replace=False)
        groups.append((slot, sorted(int(j) for j in picks)))
        seen.add((slot, state))
    return groups


def quiet_event_id(slot: int, state: str) -> str:
    return f"quiet_{EPOCH + slot * SLOT:%Y%m%dT%H%M}_{state}"


def load_reports(raw: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((raw / "spc").glob("*_rpts_filtered.csv")):
        day = datetime.strptime(path.name[:6], "%y%m%d")
        kind = None
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            for record in csv.reader(f):
                if not record:
                    continue
                if record[0] == "Time":  # A section header of one kind.
                    kind = {
                        "F_Scale": "tornado",
                        "Speed": "wind",
                        "Size": "hail",
                    }.get(record[1], record[1].lower())
                    continue
                if kind is None or len(record) < 8 or not record[0].isdigit():
                    continue
                # A report day runs from 12 UTC to 12 UTC the next day:
                hour, minute = divmod(int(record[0]), 100)
                utc = day + timedelta(hours=hour, minutes=minute)
                utc += timedelta(days=1) if hour < 12 else timedelta(0)
                rows.append(
                    {
                        "utc": utc,
                        "kind": kind,
                        "magnitude": record[1],
                        "location": record[2],
                        "state": record[4],
                        "lat": float(record[5]) if record[5] else np.nan,
                        "lon": float(record[6]) if record[6] else np.nan,
                        "comments": re.sub(r"\s+", " ", record[7]).strip(),
                    }
                )
    return pd.DataFrame(rows)


def distance_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def magnitude_text(kind: str, magnitude: str) -> str:
    if magnitude in ("UNK", ""):
        return ""
    if kind == "hail":  # Filed in hundredths of an inch.
        return f" {float(magnitude) / 100:.2f} in"
    if kind == "wind":
        return f" {magnitude} mph"
    return f" {magnitude}"


def reports_text(
    reports: pd.DataFrame,
    centroids: pd.DataFrame,
    origin: datetime,
) -> str:
    """Storm reports filed in the previous hours near the event's counties."""
    window = reports[
        (reports["utc"] < origin)
        & (reports["utc"] >= origin - timedelta(hours=REPORT_HOURS))
    ].dropna(subset=["lat", "lon"])
    lat, lon = window["lat"].to_numpy(), window["lon"].to_numpy()
    near = np.zeros(len(window), dtype=bool)
    for c in centroids.itertuples():
        near |= distance_km(lat, lon, c.lat, c.lon) <= REPORT_RADIUS_KM
    window = window[near].sort_values("utc", ascending=False).head(MAX_REPORTS)
    if window.empty:
        return (
            "No local storm reports were filed within 150 km of the counties "
            "of this event during the previous three hours."
        )
    lines = [
        f"{r.utc:%H:%M} UTC {r.kind}{magnitude_text(r.kind, r.magnitude)}, "
        f"{r.location}, {r.state}: {r.comments}"
        for r in window.itertuples()
    ]
    return (
        "Local storm reports from the previous three hours within 150 km of "
        "the counties of this event, most recent first:\n" + "\n".join(lines)
    )


def warning_text(
    event: Any,
    record: OutageRecord,
    raw: Path,
    reports: pd.DataFrame,
) -> str:
    path = raw / "nws_text" / f"{event.product_id}.txt"
    download(IEM_TEXT.format(product_id=event.product_id), path)
    product = path.read_text(encoding="utf-8", errors="replace")
    # Drop the WMO/AWIPS header lines and the warning's own county list:
    body = product.split("\n\n", 1)[1] if "\n\n" in product else product
    body = body.replace("$$", "").strip()
    body = WARNING_FOR_BLOCK.sub(r"\1  (counties withheld)\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    kind = (
        "Tornado Warning"
        if event.phenomena == "TO"
        else "Severe Thunderstorm Warning"
    )
    centroids = record.counties.iloc[event.warned_rows][["lat", "lon"]]
    return (
        f"At {event.utc_issue:%Y-%m-%d %H:%M} UTC the National Weather "
        f"Service issued a {kind}. The warning as issued follows, with the "
        "names of the counties it covers withheld; the places, coordinates "
        "and storm motion it gives are kept.\n\n"
        f"{body}\n\n{reports_text(reports, centroids, event.utc_issue)}"
    )


def quiet_text(
    slot: int,
    rows: list[int],
    record: OutageRecord,
    reports: pd.DataFrame,
) -> str:
    origin = EPOCH + slot * SLOT
    centroids = record.counties.iloc[rows][["lat", "lon"]]
    return (
        f"At {origin:%Y-%m-%d %H:%M} UTC no severe thunderstorm or tornado "
        "warning was in effect for any county of this event, and none had "
        "been issued for them during the previous twelve hours.\n\n"
        f"{reports_text(reports, centroids, origin)}"
    )


def withhold_counties(text: str, edits: list[dict[str, str]]) -> str:
    for edit in edits:
        if edit["find"] not in text:  # The sources changed since curation.
            raise ValueError(f"Curated edit {edit['find']!r} matches nothing")
        text = text.replace(edit["find"], edit["replace"])
    return text


def county_name(county: str) -> str:
    """The name a text calls a county by, e.g. "Cooke" for "Cooke County"."""
    name = county.split(",")[0]
    for suffix in (
        " County",
        " Parish",
        " Borough",
        " Census Area",
        " Municipality",
        " city",
    ):
        name = name.removesuffix(suffix)
    return name


def check_texts(
    test: pd.DataFrame,
    texts: dict[str, str],
    withheld: dict[str, dict],
) -> None:
    """Check that no text names a county of its own rows."""
    for event_id, text in texts.items():
        counties = test.loc[test["event_id"] == event_id, "county"]
        # Blank every occurrence of a place curated as kept:
        masked = list(text)
        for place in withheld.get(event_id, {}).get("kept", []):
            start = text.find(place)
            while start != -1:
                masked[start : start + len(place)] = " " * len(place)
                start = text.find(place, start + 1)
        rest = "".join(masked)
        named = [
            county
            for county in counties
            if re.search(rf"(?i)\b{re.escape(county_name(county))}\b", rest)
        ]
        if named:
            raise ValueError(f"The text of {event_id} names {named}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--raw-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, default=Path("data"))
args = parser.parse_args()

fetch_sources(args.raw_dir)
counties = load_counties(args.raw_dir)
outages = load_outages(args.raw_dir, counties)
events = load_warnings(args.raw_dir)
record = OutageRecord(counties, outages, events)
rng = np.random.default_rng(SEED)

rows = train_rows(events, record, rng)
num_warned = sum(row["event_id"].startswith("nws_") for row in rows) // 2
num_quiet = round(QUIET_SHARE * num_warned / QUIET_COUNTIES_PER_EVENT)
train_slots = slot_of(TRAIN_START), slot_of(TRAIN_END)
for slot, group in quiet_groups(record, *train_slots, num_quiet, rng):
    event_id = quiet_event_id(slot, record.counties.iloc[group[0]]["state"])
    rows.extend(record.row(i, slot, event_id, "train") for i in group)

# Take shuffled test warnings and their controls until the rows are filled:
reports = load_reports(args.raw_dir)
texts: dict[str, str] = {}
num_test_rows = 0
for event in candidate_warnings(events, record, rng).itertuples():
    if num_test_rows >= TEST_EVENT_ROWS:
        break
    controls = record.controls(event.warned_rows, event.slot)
    num_rows = len(event.warned_rows) + len(controls)
    if (
        len(controls) < len(event.warned_rows)
        or num_test_rows + num_rows > TEST_EVENT_ROWS
    ):
        continue
    try:
        texts[event.event_id] = warning_text(
            event, record, args.raw_dir, reports
        )
    except FileNotFoundError:  # The archive has no text for this warning.
        continue
    for i in event.warned_rows + controls:
        rows.append(record.row(i, event.slot, event.event_id, "test"))
    num_test_rows += num_rows

# Quiet test hours run until the day after the last warning:
last_day = int(events["slot"].max()) // SLOTS_PER_DAY
test_slots = slot_of(TEST_START), (last_day + 1) * SLOTS_PER_DAY
num_quiet = round(QUIET_SHARE * len(texts))
for slot, group in quiet_groups(record, *test_slots, num_quiet, rng):
    event_id = quiet_event_id(slot, record.counties.iloc[group[0]]["state"])
    rows.extend(record.row(i, slot, event_id, "test") for i in group)
    texts[event_id] = quiet_text(slot, group, record, reports)

withheld = json.loads(WITHHELD.read_text())
if stale := set(withheld) - set(texts):
    raise ValueError(f"Curated edits for events no longer built: {stale}")
texts = {
    event_id: withhold_counties(
        text, withheld.get(event_id, {}).get("edits", [])
    )
    for event_id, text in texts.items()
}

table = pd.DataFrame(rows)[METADATA_COLUMNS + FEATURES + [TARGET]]
table = table.sort_values(
    ["split", "origin_utc", "event_id", "county_fips"],
    kind="stable",
).reset_index(drop=True)
check_texts(table[table["split"] == "test"], texts, withheld)

args.out.mkdir(parents=True, exist_ok=True)
table.to_csv(args.out / "table.csv", index=False)
descriptions = {
    "description": DESCRIPTION,
    "columns": COLUMN_DESCRIPTIONS,
    "classes": CLASS_DESCRIPTIONS,
    "events": texts,
}
(args.out / "descriptions.json").write_text(
    json.dumps(descriptions, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"Wrote {len(table):,} rows of {len(texts)} test events to {args.out}")
