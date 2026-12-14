from langchain_tavily import TavilySearch
from langchain_community.tools import DuckDuckGoSearchRun
import json
import pandas as pd
from langchain_core.tools import tool
from rag import search_documents

import pandas as pd
from langchain_core.tools import tool
from dotenv import load_dotenv
load_dotenv()


CSV_PATH = 'database_file.csv'

def _load_df() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()

    df["is_available"] = df["is_available"].astype(str).str.upper() == "TRUE"

    df["date_slot"] = pd.to_datetime(df["date_slot"], errors="coerce")

    df["doctor_name"] = df["doctor_name"].astype(str).str.lower().str.strip()
    df["specialization"] = df["specialization"].astype(str).str.lower().str.strip()

    df["patient_to_attend"] = (
        df["patient_to_attend"]
        .astype(str)
        .str.strip()
        .replace("nan", "")
        .str.replace(r"\.0$", "", regex=True)
    )

    return df

tavily_tool = TavilySearch(
    max_results=3,
    # topic="general",
    # include_answer=False,
    # include_raw_content=False,
    # include_images=False,
    # include_image_descriptions=False,
    # search_depth="basic",
    # time_range="day",
    # include_domains=None,
    # exclude_domains=None,
    # country=None
    # include_favicon=False
    # include_usage=False
)

search_ddgs = DuckDuckGoSearchRun()


@tool
def get_available_slots(
    specialization: str = "",
    doctor_name: str = "",
    date_filter: str = "",
) -> list:
    """
    Return available (is_available=TRUE) appointment slots.

    Args:
        specialization: Filter by specialization, e.g. 'general dentist'. Leave empty to skip.
        doctor_name: Filter by doctor name (case-insensitive), e.g. 'jack muller'. Leave empty to skip.
        date_filter: Filter by date string M/D/YYYY, e.g. '5/10/2026'. Leave empty to skip.

    Returns:
        List of dicts with keys: date_slot, specialization, doctor_name.
        Returns at most 20 rows to keep response concise.
    """
    df = _load_df()
    mask = df["is_available"]

    if specialization:
        mask = mask & (df["specialization"] == specialization.lower().strip())
    if doctor_name:
        mask = mask & (df["doctor_name"] == doctor_name.lower().strip())
    if date_filter:
        try:
            target_date = pd.to_datetime(date_filter).date()
            mask = mask & (df["date_slot"].dt.date == target_date)
        except Exception:
            pass

    result = df[mask][["date_slot", "specialization", "doctor_name"]].copy()
    result["date_slot"] = result["date_slot"].dt.strftime("%-m/%-d/%Y %-H:%M")
    # return result.head(20).to_dict(orient="records")
    return result.head(20).to_markdown(index=False)


@tool
def get_patient_appointments(patient_id: str) -> list:
    """
    Return all booked appointments for a given patient ID.

    Args:
        patient_id: Numeric patient ID string, e.g. '88088'.

    Returns:
        List of dicts with keys: date_slot, specialization, doctor_name, patient_to_attend.
    """
    df = _load_df()
    mask = df["patient_to_attend"] == str(patient_id).strip()
    result = df[mask][["date_slot", "specialization", "doctor_name", "patient_to_attend"]].copy()
    result["date_slot"] = result["date_slot"].dt.strftime("%-m/%-d/%Y %-H:%M")
    # return result.to_dict(orient="records")
    return result.head(20).to_markdown(index=False)



def _save_df(df: pd.DataFrame):
    df.to_csv(CSV_PATH, index=False)


@tool
def book_appointment(patient_id: str, doctor_name: str, date_slot: str) -> str:
    """
    Book an appointment if slot is available.

    Args:
        patient_id: Patient ID (string)
        doctor_name: Doctor name
        date_slot: Date/time string (e.g. '2026-06-27 10:00')

    Returns:
        JSON string with booking result.
    """

    df = _load_df()

    doctor_name = doctor_name.lower().strip()

    # normalize datetime
    try:
        slot_time = pd.to_datetime(date_slot, errors="raise")
    except Exception:
        return json.dumps({
            "status": "error",
            "message": "Invalid date format. Use YYYY-MM-DD HH:MM"
        })

    # match slot
    match = (
        (df["doctor_name"].str.lower().str.strip() == doctor_name) &
        (df["date_slot"] == slot_time) &
        (df["is_available"] == True)
    )

    if not match.any():
        return json.dumps({
            "status": "failed",
            "message": "Slot not available or does not exist"
        })

    # book it
    df.loc[match, "is_available"] = False
    df.loc[match, "patient_to_attend"] = str(patient_id)

    _save_df(df)

    return json.dumps({
        "status": "success",
        "message": "Appointment booked successfully",
        "data": {
            "patient_id": patient_id,
            "doctor_name": doctor_name,
            "date_slot": str(slot_time)
        }
    })


toolsx = [search_ddgs,get_available_slots,get_patient_appointments,book_appointment,tavily_tool,search_documents]