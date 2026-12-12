import pandas as pd


def calculate_adherence(schedule, activity):
    """Count productive state intervals intersecting scheduled shifts.

    The next timestamp closes a state. No time is inferred beyond the last event.
    """
    for frame, fields in [(schedule, ["ShiftStart", "ShiftEnd"]), (activity, ["Timestamp", "Status"])]:
        required = ["Agent", *fields]
        if frame.empty or not set(required) <= set(frame) or frame[required].isna().any().any():
            raise ValueError("Provide complete rows for " + ", ".join(required))
        for field in fields:
            if field != "Status":
                frame[field] = pd.to_datetime(frame[field], errors="raise")
    if activity.duplicated(["Agent", "Timestamp"]).any():
        raise ValueError("Provide one status per agent and timestamp.")
    if not schedule.Agent.isin(activity.Agent).any():
        raise ValueError("No matching agents. Check both files.")
    result = []
    for agent, shifts in schedule.sort_values("ShiftStart").groupby("Agent"):
        if (shifts.ShiftEnd <= shifts.ShiftStart).any() or (shifts.ShiftStart < shifts.ShiftEnd.shift()).any():
            raise ValueError(f"Check reversed or overlapping shifts for {agent}")
        events = activity[activity.Agent == agent].sort_values("Timestamp")
        end = events.Timestamp.shift(-1)
        productive = events.Status.isin(["On Call", "Available"])
        planned = (shifts.ShiftEnd - shifts.ShiftStart).sum().total_seconds()
        worked = 0
        for shift in shifts.itertuples():
            overlap = end.clip(upper=shift.ShiftEnd) - events.Timestamp.clip(lower=shift.ShiftStart)
            worked += overlap[productive].dt.total_seconds().clip(lower=0).sum()
        result.append({"Agent": agent, "Adherence (%)": 100 * worked / planned,
                       "Adherent Time (min)": worked / 60, "Scheduled Time (min)": planned / 60})
    return pd.DataFrame(result)
