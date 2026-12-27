"""Per-satellite TLE indexing and epoch lookup helpers."""
from datetime import timezone
import pandas as pd
from tqdm import tqdm

def _epoch_to_tt(ts, entry):
    """Convert TLE entry EPOCH to Skyfield terrestrial time (tt) in days."""
    raw = entry.get("EPOCH")
    dt = pd.to_datetime(raw).to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    t = ts.from_datetime(dt)
    return t.tt


def _tle_line(entry, line_num):
    """Get TLE line from entry; support TLE_LINE1/TLE_LINE2 or LINE1/LINE2."""
    key1 = f"TLE_LINE{line_num}"
    key2 = f"LINE{line_num}"
    if key1 in entry:
        return entry[key1]
    if key2 in entry:
        return entry[key2]
    return None


def build_tle_index(sat_data, ts):
    """
    Build per-NORAD list of (epoch_tt, line1, line2) sorted by epoch_tt.
    sat_data: dict from TLEDataHandler.process_tle_data() keyed by NORAD (str).
    """
    index = {}
    for norad_str, records in tqdm(sat_data.items(), desc="Building TLE index", unit="sat"):
        rows = []
        for rec in records:
            line1 = _tle_line(rec, 1)
            line2 = _tle_line(rec, 2)
            if not line1 or not line2:
                continue
            try:
                epoch_tt = _epoch_to_tt(ts, rec)
            except Exception:
                continue
            rows.append((epoch_tt, line1, line2))
        rows.sort(key=lambda x: x[0])
        if rows:
            index[norad_str] = rows
    print(f"  TLE index built: {len(index)} satellites.", flush=True)
    return index


def find_latest_tle_before(tle_list, time_tt):
    """Return (line1, line2) for the latest TLE with epoch_tt <= time_tt, or None."""
    idx = None
    for i, (epoch_tt, _, _) in enumerate(tle_list):
        if epoch_tt <= time_tt:
            idx = i
        else:
            break
    if idx is None:
        return None
    _, line1, line2 = tle_list[idx]
    return line1, line2


# Tolerance (days) when matching TLE epoch to stored prediction time (~8.6 s)
# Avoids picking the wrong TLE when our parsed epoch_tt differs slightly from dataset .tt
TLE_EPOCH_TOLERANCE_DAYS = 0.0001


def find_tle_closest_epoch(tle_list, time_tt):
    """
    Return (line1, line2) for the TLE whose epoch_tt is closest to time_tt,
    among TLEs with epoch_tt <= time_tt + TLE_EPOCH_TOLERANCE_DAYS (never use a TLE from the future).
    Handles float mismatch between stored prediction_time.tt and our parsed TLE epochs.
    """
    if not tle_list:
        return None
    cutoff = time_tt + TLE_EPOCH_TOLERANCE_DAYS
    best_idx = None
    best_epoch = -1.0
    for i, (epoch_tt, _, _) in enumerate(tle_list):
        if epoch_tt > cutoff:
            break
        if epoch_tt >= best_epoch:
            best_epoch = epoch_tt
            best_idx = i
    if best_idx is None:
        return None
    _, line1, line2 = tle_list[best_idx]
    return line1, line2
