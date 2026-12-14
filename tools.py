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