from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Career Progression Analyzer",
    page_icon="CP",
    layout="wide",
    initial_sidebar_state="expanded",
)


REQUIRED_FIELDS = {
    "years_at_company": {
        "label": "Years at company",
        "aliases": [
            "years at company",
            "yearsatcompany",
            "tenure",
            "company tenure",
            "years in company",
        ],
    },
    "years_in_current_role": {
        "label": "Years in current role",
        "aliases": [
            "years in current role",
            "yearsincurrentrole",
            "role tenure",
            "years in role",
        ],
    },
    "years_since_last_promotion": {
        "label": "Years since last promotion",
        "aliases": [
            "years since last promotion",
            "yearssincelastpromotion",
            "promotion gap",
            "years since promotion",
        ],
    },
    "training_times_last_year": {
        "label": "Training times last year",
        "aliases": [
            "training times last year",
            "trainingtimeslastyear",
            "trainings last year",
            "training count",
            "training",
        ],
    },
}

OPTIONAL_FIELDS = {
    "employee_name": {
        "label": "Employee name",
        "aliases": ["employee name", "employeename", "name", "employee"],
    },
    "employee_id": {
        "label": "Employee ID",
        "aliases": [
            "employee id",
            "employeeid",
            "employee number",
            "employeenumber",
            "id",
        ],
    },
    "department": {
        "label": "Department",
        "aliases": ["department", "business unit", "team", "function"],
    },
    "job_role": {
        "label": "Job role",
        "aliases": ["job role", "jobrole", "role", "designation", "title"],
    },
    "performance_rating": {
        "label": "Performance rating",
        "aliases": ["performance rating", "performancerating", "performance", "rating"],
    },
    "job_level": {
        "label": "Job level",
        "aliases": ["job level", "joblevel", "level", "grade"],
    },
    "attrition": {
        "label": "Attrition",
        "aliases": ["attrition", "left", "exited", "active status"],
    },
    "years_with_current_manager": {
        "label": "Years with current manager",
        "aliases": [
            "years with current manager",
            "yearswithcurrmanager",
            "manager tenure",
            "years with manager",
        ],
    },
    "total_working_years": {
        "label": "Total working years",
        "aliases": ["total working years", "totalworkingyears", "experience", "total experience"],
    },
    "training_need": {
        "label": "Training need indicator",
        "aliases": ["training need", "trainingneedindicator", "development need"],
    },
}


def normalize_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def find_matching_column(columns: list[str], aliases: list[str]) -> str | None:
    normalized = {normalize_header(column): column for column in columns}
    normalized_aliases = [normalize_header(alias) for alias in aliases]
    for alias in normalized_aliases:
        if alias in normalized:
            return normalized[alias]
    for column in columns:
        compact_column = normalize_header(column)
        if any(alias and (alias in compact_column or compact_column in alias) for alias in normalized_aliases):
            return column
    return None


def detect_mappings(columns: list[str]) -> dict[str, str | None]:
    definitions = {**REQUIRED_FIELDS, **OPTIONAL_FIELDS}
    return {
        key: find_matching_column(columns, definition["aliases"])
        for key, definition in definitions.items()
    }


def make_sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    roles = ["Security Engineer", "Product Manager", "Sales Executive", "Data Analyst"]
    departments = ["Engineering", "Product", "Sales", "People"]
    rows = 48
    years_at_company = rng.integers(1, 18, rows)
    years_in_role = np.minimum(years_at_company, rng.integers(0, 9, rows))
    years_since_promotion = np.minimum(years_in_role, rng.integers(0, 8, rows))
    performance = rng.choice([2, 3, 3, 4, 4, 5], rows)
    return pd.DataFrame(
        {
            "EmployeeNumber": np.arange(1001, 1001 + rows),
            "EmployeeName": [f"Employee {number:02d}" for number in range(1, rows + 1)],
            "Department": rng.choice(departments, rows),
            "JobRole": rng.choice(roles, rows),
            "Age": rng.integers(24, 59, rows),
            "Attrition": rng.choice(["No", "No", "No", "Yes"], rows),
            "PerformanceRating": performance,
            "JobLevel": np.clip(np.ceil(years_at_company / 5), 1, 5).astype(int),
            "TotalWorkingYears": years_at_company + rng.integers(1, 12, rows),
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_role,
            "YearsSinceLastPromotion": years_since_promotion,
            "TrainingTimesLastYear": rng.integers(0, 7, rows),
            "YearsWithCurrManager": np.minimum(years_at_company, rng.integers(0, 10, rows)),
        }
    )


@st.cache_data(show_spinner=False)
def read_file(file_bytes: bytes, filename: str, sheet_name: str | int | None = None) -> pd.DataFrame:
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else "csv"
    stream = io.BytesIO(file_bytes)
    if extension in {"xlsx", "xls", "xlsm", "ods"}:
        return pd.read_excel(stream, sheet_name=sheet_name if sheet_name is not None else 0)
    separator = "\t" if extension == "tsv" else None
    return pd.read_csv(stream, sep=separator, engine="python")


def available_sheets(file_bytes: bytes, filename: str) -> list[str]:
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if extension not in {"xlsx", "xls", "xlsm", "ods"}:
        return []
    workbook = pd.ExcelFile(io.BytesIO(file_bytes))
    return workbook.sheet_names


def numeric_series(frame: pd.DataFrame, column: str | None, default: float = 0) -> pd.Series:
    if column is None or column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce")
    return values.fillna(default).clip(lower=0)


def as_bool_series(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    return values.isin({"yes", "y", "true", "1", "left", "exited"})


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.div(denominator.replace(0, np.nan))
    return result.replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)


def score_level(score: float, cutoff: int) -> str:
    if score >= cutoff:
        return "High"
    if score >= max(25, cutoff * 0.55):
        return "Medium"
    return "Low"


def assign_cluster_labels(frame: pd.DataFrame, cluster_column: str) -> dict[int, str]:
    summary = (
        frame.groupby(cluster_column)[
            [
                "YearsAtCompany",
                "YearsInCurrentRole",
                "YearsSinceLastPromotion",
                "TrainingTimesLastYear",
                "ManagerStabilityIndicator",
            ]
        ]
        .mean()
        .fillna(0)
    )
    labels: dict[int, str] = {}
    for cluster_id, row in summary.iterrows():
        if row["YearsSinceLastPromotion"] >= max(3, row["YearsAtCompany"] * 0.3) and row["YearsInCurrentRole"] >= 3:
            label = "Promotion-stalled"
        elif row["TrainingTimesLastYear"] >= 3 and row["YearsSinceLastPromotion"] <= 2:
            label = "Growth-oriented"
        elif row["ManagerStabilityIndicator"] >= 0.65 and row["YearsSinceLastPromotion"] <= 3:
            label = "Stable contributors"
        else:
            label = "Career explorers"
        labels[int(cluster_id)] = label
    return labels


def add_cluster_segments(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    result = frame.copy()
    features = result[
        [
            "YearsAtCompany",
            "YearsInCurrentRole",
            "YearsSinceLastPromotion",
            "TrainingTimesLastYear",
            "YearsWithCurrManager",
        ]
    ].copy()
    if len(result) < 4:
        result["CareerCluster"] = "Insufficient sample"
        return result, "Clustering requires at least four rows; recommendations use the promotion-gap score."

    features = features.fillna(features.median(numeric_only=True)).fillna(0)
    cluster_count = min(4, max(2, int(np.sqrt(len(result) / 2))))
    cluster_count = min(cluster_count, len(result) - 1)
    scaled = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    result["_cluster_id"] = model.fit_predict(scaled)
    labels = assign_cluster_labels(result, "_cluster_id")
    result["CareerCluster"] = result["_cluster_id"].map(labels).fillna("Career explorers")
    result = result.drop(columns="_cluster_id")
    return result, f"K-Means grouped the active sample into {cluster_count} career trajectory patterns."


def analyze_data(frame: pd.DataFrame, mappings: dict[str, str | None], cutoff: int) -> tuple[pd.DataFrame, str]:
    result = frame.copy()
    source_map = {
        "YearsAtCompany": mappings["years_at_company"],
        "YearsInCurrentRole": mappings["years_in_current_role"],
        "YearsSinceLastPromotion": mappings["years_since_last_promotion"],
        "TrainingTimesLastYear": mappings["training_times_last_year"],
        "YearsWithCurrManager": mappings.get("years_with_current_manager"),
    }
    for output_column, source_column in source_map.items():
        result[output_column] = numeric_series(result, source_column)

    result["PromotionGapRatio"] = safe_ratio(result["YearsSinceLastPromotion"], result["YearsAtCompany"])
    result["RoleStagnationIndex"] = safe_ratio(result["YearsInCurrentRole"], result["YearsAtCompany"])
    result["TrainingIntensityScore"] = safe_ratio(
        result["TrainingTimesLastYear"], result["YearsAtCompany"]
    )
    result["ManagerStabilityIndicator"] = safe_ratio(
        result["YearsWithCurrManager"], result["YearsAtCompany"]
    ).clip(upper=1)

    total_years = numeric_series(result, mappings.get("total_working_years"))
    career_years = total_years.where(total_years > 0, result["YearsAtCompany"])
    result["CareerStage"] = pd.cut(
        career_years,
        bins=[-np.inf, 3, 8, 15, np.inf],
        labels=["Early career", "Developing", "Established", "Veteran"],
    ).astype(str)

    gap_years = result["YearsSinceLastPromotion"]
    role_years = result["YearsInCurrentRole"]
    training = result["TrainingTimesLastYear"]
    gap_score = (
        np.select([gap_years >= 5, gap_years >= 3, gap_years >= 2], [45, 30, 18], default=8)
        + np.select([role_years >= 5, role_years >= 3, role_years >= 2], [30, 20, 10], default=0)
        + np.select(
            [result["PromotionGapRatio"] >= 0.5, result["PromotionGapRatio"] >= 0.3],
            [10, 6],
            default=0,
        )
        + np.select([training == 0, training <= 1], [10, 6], default=0)
        + np.where(
            (result["ManagerStabilityIndicator"] < 0.35) & (result["YearsAtCompany"] > 2),
            5,
            0,
        )
    )
    result["PromotionGapScore"] = np.clip(gap_score, 0, 100).round(0).astype(int)
    result["PromotionGapLevel"] = result["PromotionGapScore"].apply(lambda value: score_level(value, cutoff))

    performance = numeric_series(result, mappings.get("performance_rating"))
    if mappings.get("performance_rating") is None:
        performance = pd.Series(0, index=result.index, dtype=float)
    high_performance = performance >= 4
    attrition = (
        as_bool_series(result[mappings["attrition"]])
        if mappings.get("attrition") in result
        else pd.Series(False, index=result.index)
    )

    result["RecommendedAction"] = np.select(
        [
            (result["PromotionGapScore"] >= cutoff) & high_performance,
            result["PromotionGapScore"] >= cutoff,
            result["PromotionGapScore"] >= max(25, cutoff * 0.55),
        ],
        [
            "Promotion review now",
            "Career progression review",
            "Create development plan",
        ],
        default="On track",
    )
    result["RecommendationReason"] = np.select(
        [
            (result["PromotionGapScore"] >= cutoff) & high_performance,
            result["PromotionGapScore"] >= cutoff,
            result["TrainingTimesLastYear"] <= 1,
        ],
        [
            "High stagnation signal paired with strong performance.",
            "Promotion and role trajectory should be reviewed.",
            "Low recent training participation may be limiting growth.",
        ],
        default="Career movement and development signals look balanced.",
    )
    active = ~attrition
    retention_index = (
        result["PromotionGapScore"] * 0.7
        + np.where(active, 15, 0)
        + np.where(result["ManagerStabilityIndicator"] < 0.35, 10, 0)
        + np.where(training <= 1, 8, 0)
    )
    result["RetentionOpportunityIndex"] = np.clip(retention_index, 0, 100).round(0).astype(int)
    result["RetentionOpportunity"] = np.select(
        [
            ~active,
            result["RetentionOpportunityIndex"] >= 70,
            result["RetentionOpportunityIndex"] >= 45,
        ],
        ["Not active", "Priority intervention", "Targeted conversation"],
        default="Monitor",
    )
    result["TrainingNeedIndicator"] = np.select(
        [training <= 1, training == 2],
        ["Immediate", "Recommended"],
        default="On track",
    )
    result["ManagerStabilityImpact"] = np.select(
        [
            result["ManagerStabilityIndicator"] < 0.35,
            result["ManagerStabilityIndicator"] >= 0.65,
        ],
        ["Low continuity", "Stable"],
        default="Mixed",
    )
    result, cluster_note = add_cluster_segments(result)

    employee_name = mappings.get("employee_name")
    employee_id = mappings.get("employee_id")
    if employee_name in result:
        result["Employee"] = result[employee_name].astype(str)
    elif employee_id in result:
        result["Employee"] = result[employee_id].astype(str)
    else:
        result["Employee"] = [f"Employee {index + 1}" for index in range(len(result))]
    return result, cluster_note


def download_excel(frame: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Promotion Analysis")
    return output.getvalue()


def show_intro() -> None:
    st.title("Career Progression Analyzer")
    st.caption("Live workforce insights for better promotion and retention conversations")
    st.write(
        "Start with a CSV or spreadsheet. The analyzer detects your columns, scores career progression signals, "
        "and creates a ready-to-share review file."
    )
    intro_columns = st.columns(4)
    intro_columns[0].metric("1", "Upload")
    intro_columns[1].metric("2", "Map")
    intro_columns[2].metric("3", "Review")
    intro_columns[3].metric("4", "Export")
    st.info(
        "Your file is analyzed in memory for this session. Nothing is saved to a database. "
        "For Google Sheets, export as CSV or XLSX before uploading."
    )
    st.markdown("### Your file should include")
    st.dataframe(
        pd.DataFrame(
            {
                "Field": [
                    "YearsAtCompany",
                    "YearsInCurrentRole",
                    "YearsSinceLastPromotion",
                    "TrainingTimesLastYear",
                    "Optional context",
                ],
                "Why it matters": [
                    "Measures organizational tenure.",
                    "Shows time in the current role.",
                    "Signals the promotion gap.",
                    "Shows recent development activity.",
                    "Department, role, performance, attrition, and manager tenure improve recommendations.",
                ],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown("### Prefer to explore first?")
    st.write("Choose **Try sample data** in the sidebar to see the complete experience with an example workforce file.")
    st.download_button(
        "Download sample template",
        data=make_sample_data().to_csv(index=False).encode("utf-8"),
        file_name="career_progression_template.csv",
        mime="text/csv",
    )


def main() -> None:
    st.sidebar.title("Career Progression Analyzer")
    st.sidebar.caption("Live analysis workspace")
    source = st.sidebar.radio("Data source", ["Upload a file", "Try sample data"], index=0)
    uploaded_file = None
    selected_sheet: str | int | None = None
    if source == "Upload a file":
        st.title("Career Progression Analyzer")
        st.caption("Live workforce insights for better promotion and retention conversations")
        with st.container(border=True):
            st.subheader("Start with your workforce file")
            st.write("Upload once. Change filters and thresholds later to update the results instantly.")
            uploaded_file = st.file_uploader(
                "Upload workforce data",
                type=["csv", "tsv", "xlsx", "xls", "xlsm", "ods", "spreadsheet", "spreadsheets"],
                help="CSV and Excel files are supported. Export Google Sheets as CSV or XLSX first.",
            )
        if uploaded_file is None:
            show_intro()
            return
        file_bytes = uploaded_file.getvalue()
        sheets = available_sheets(file_bytes, uploaded_file.name)
        if sheets:
            selected_sheet = st.sidebar.selectbox("Worksheet", sheets)
        try:
            raw_frame = read_file(file_bytes, uploaded_file.name, selected_sheet)
        except Exception as error:
            st.error(f"Could not read this file: {error}")
            st.info("Try exporting the sheet as CSV or XLSX, then upload it again.")
            return
        source_label = uploaded_file.name
    else:
        raw_frame = make_sample_data()
        source_label = "Built-in sample workforce data"

    if raw_frame.empty or len(raw_frame.columns) == 0:
        st.warning("The uploaded file does not contain any rows or columns.")
        return
    raw_frame.columns = [str(column).strip() or f"Unnamed {index + 1}" for index, column in enumerate(raw_frame.columns)]
    columns = list(raw_frame.columns)
    detected = detect_mappings(columns)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Column mapping")
    st.sidebar.caption("We detected likely matches. Change any field that was not recognized.")
    mappings: dict[str, str | None] = {}
    for key, definition in REQUIRED_FIELDS.items():
        options = ["Not mapped"] + columns
        detected_value = detected.get(key)
        default_index = options.index(detected_value) if detected_value in options else 0
        chosen = st.sidebar.selectbox(
            f"{definition['label']} *",
            options,
            index=default_index,
            key=f"required_{key}",
        )
        mappings[key] = None if chosen == "Not mapped" else chosen
    with st.sidebar.expander("Optional fields", expanded=False):
        for key, definition in OPTIONAL_FIELDS.items():
            options = ["Not available"] + columns
            detected_value = detected.get(key)
            default_index = options.index(detected_value) if detected_value in options else 0
            chosen = st.selectbox(
                definition["label"],
                options,
                index=default_index,
                key=f"optional_{key}",
            )
            mappings[key] = None if chosen == "Not available" else chosen

    cutoff = st.sidebar.slider(
        "High promotion-gap threshold",
        min_value=35,
        max_value=80,
        value=50,
        step=5,
        help="Employees at or above this score are prioritized for a promotion or career review.",
    )
    missing = [REQUIRED_FIELDS[key]["label"] for key, value in mappings.items() if key in REQUIRED_FIELDS and value is None]
    if missing:
        st.warning("Map the required fields in the sidebar to start the analysis: " + ", ".join(missing))
        st.dataframe(raw_frame.head(10), hide_index=True, use_container_width=True)
        return

    with st.spinner("Analyzing career progression signals..."):
        analyzed, cluster_note = analyze_data(raw_frame, mappings, cutoff)
    department_column = mappings.get("department")
    role_column = mappings.get("job_role")

    st.title("Career Progression Analyzer")
    st.caption(
        f"Live analysis  |  Updated {datetime.now().strftime('%d %b %Y, %H:%M')}  |  "
        f"Source: {source_label}  |  {len(analyzed):,} employee records  |  {len(raw_frame.columns):,} input columns"
    )
    st.info(
        "This is a decision-support model, not an automatic employment decision. "
        "Use the recommendations alongside manager context, employee conversations, and company policy."
    )
    with st.expander("How the recommendations work", expanded=False):
        st.write(
            "The Promotion Gap Score combines time since promotion, time in the current role, "
            "tenure-adjusted stagnation, recent training, and manager continuity. "
            "High scores paired with strong performance become promotion-review recommendations. "
            "Retention Opportunity Index adds active-employee, training, and manager-continuity signals."
        )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Explore results")
    department_values = sorted(analyzed[department_column].dropna().astype(str).unique()) if department_column else []
    role_values = sorted(analyzed[role_column].dropna().astype(str).unique()) if role_column else []
    stage_values = sorted(analyzed["CareerStage"].dropna().astype(str).unique())
    cluster_values = sorted(analyzed["CareerCluster"].dropna().astype(str).unique())
    department_filter = st.sidebar.selectbox("Department", ["All"] + department_values)
    role_filter = st.sidebar.selectbox("Role", ["All"] + role_values)
    stage_filter = st.sidebar.selectbox("Career stage", ["All"] + stage_values)
    cluster_filter = st.sidebar.selectbox("Career cluster", ["All"] + cluster_values)
    opportunity_threshold = st.sidebar.slider(
        "Minimum retention opportunity index",
        min_value=0,
        max_value=100,
        value=45,
        step=5,
    )

    filtered = analyzed.copy()
    if department_filter != "All" and department_column:
        filtered = filtered[filtered[department_column].astype(str) == department_filter]
    if role_filter != "All" and role_column:
        filtered = filtered[filtered[role_column].astype(str) == role_filter]
    if stage_filter != "All":
        filtered = filtered[filtered["CareerStage"] == stage_filter]
    if cluster_filter != "All":
        filtered = filtered[filtered["CareerCluster"] == cluster_filter]
    filtered["PromotionGapLevel"] = filtered["PromotionGapScore"].apply(
        lambda value: score_level(value, cutoff)
    )
    if filtered.empty:
        st.warning(
            "No records match the current filters. Adjust the department, role, career stage, "
            "cluster, or retention threshold in the sidebar."
        )
        st.dataframe(filtered, hide_index=True, use_container_width=True)
        return
    priority = filtered[filtered["RetentionOpportunityIndex"] >= opportunity_threshold]
    high_gap = filtered[filtered["PromotionGapScore"] >= cutoff]

    overview, monitor, retention, managers, export = st.tabs(
        ["Overview", "Promotion monitor", "Retention opportunities", "Manager insights", "Data & export"]
    )
    with overview:
        metric_columns = st.columns(4)
        metric_columns[0].metric("Employees in view", f"{len(filtered):,}")
        metric_columns[1].metric("High-gap records", f"{len(high_gap):,}")
        metric_columns[2].metric("Priority opportunities", f"{len(priority):,}")
        median_gap = int(filtered["YearsSinceLastPromotion"].median()) if len(filtered) else 0
        metric_columns[3].metric("Median years since promotion", str(median_gap))
        st.markdown("### Career trajectory mix")
        if len(filtered):
            chart_columns = st.columns(2)
            cluster_counts = filtered["CareerCluster"].value_counts().rename_axis("Career cluster").reset_index(name="Employees")
            chart_columns[0].plotly_chart(
                px.bar(cluster_counts, x="Career cluster", y="Employees", color="Career cluster", title="Career clusters"),
                use_container_width=True,
            )
            action_counts = filtered["RecommendedAction"].value_counts().rename_axis("Recommended action").reset_index(name="Employees")
            chart_columns[1].plotly_chart(
                px.bar(action_counts, x="Employees", y="Recommended action", orientation="h", color="Recommended action", title="Recommended actions"),
                use_container_width=True,
            )
        st.caption(cluster_note)
        st.markdown("### Highest-priority records")
        overview_columns = ["Employee", "CareerCluster", "CareerStage", "PromotionGapScore", "PromotionGapLevel", "RecommendedAction", "RetentionOpportunityIndex"]
        st.dataframe(
            filtered.sort_values(["PromotionGapScore", "RetentionOpportunityIndex"], ascending=False)[overview_columns].head(12),
            hide_index=True,
            use_container_width=True,
        )

    with monitor:
        st.subheader("Promotion gap monitor")
        st.write(
            f"High-gap records are employees with a score of {cutoff} or above. "
            "Use the list to start structured career-progression reviews."
        )
        if role_column and len(high_gap):
            role_summary = (
                high_gap.groupby(role_column)
                .agg(
                    Employees=("Employee", "count"),
                    AverageGapScore=("PromotionGapScore", "mean"),
                    AverageYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
                )
                .reset_index()
                .sort_values("Employees", ascending=False)
            )
            st.plotly_chart(
                px.bar(role_summary, x=role_column, y="Employees", color="AverageGapScore", title="High-gap employees by role"),
                use_container_width=True,
            )
            st.dataframe(role_summary.round(1), hide_index=True, use_container_width=True)
        monitor_columns = [
            "Employee",
            *( [department_column] if department_column else [] ),
            *( [role_column] if role_column else [] ),
            "YearsAtCompany",
            "YearsInCurrentRole",
            "YearsSinceLastPromotion",
            "PromotionGapScore",
            "PromotionGapLevel",
            "RecommendedAction",
            "RecommendationReason",
        ]
        st.dataframe(
            high_gap.sort_values("PromotionGapScore", ascending=False)[monitor_columns],
            hide_index=True,
            use_container_width=True,
        )

    with retention:
        st.subheader("Retention opportunity panel")
        st.write(
            "These records combine career stagnation signals with active-employee indicators "
            "to focus intervention where a thoughtful career conversation may help."
        )
        if len(priority):
            retention_columns = [
                "Employee",
                *( [department_column] if department_column else [] ),
                *( [role_column] if role_column else [] ),
                "RetentionOpportunityIndex",
                "RetentionOpportunity",
                "RecommendedAction",
                "TrainingNeedIndicator",
                "ManagerStabilityImpact",
                "RecommendationReason",
            ]
            st.dataframe(
                priority.sort_values("RetentionOpportunityIndex", ascending=False)[retention_columns],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.success("No records meet the current retention-opportunity threshold.")
        retention_counts = filtered["RetentionOpportunity"].value_counts().rename_axis("Opportunity").reset_index(name="Employees")
        st.plotly_chart(
            px.pie(retention_counts, names="Opportunity", values="Employees", title="Retention opportunity mix"),
            use_container_width=True,
        )

    with managers:
        st.subheader("Managerial insights")
        manager_summary = filtered.groupby("ManagerStabilityImpact").agg(
            Employees=("Employee", "count"),
            AverageCareerGrowth=("YearsSinceLastPromotion", "mean"),
            AverageGapScore=("PromotionGapScore", "mean"),
            AverageOpportunityIndex=("RetentionOpportunityIndex", "mean"),
        ).reset_index()
        st.dataframe(manager_summary.round(1), hide_index=True, use_container_width=True)
        if len(filtered):
            manager_chart = px.scatter(
                filtered,
                x="YearsWithCurrManager",
                y="YearsSinceLastPromotion",
                color="ManagerStabilityImpact",
                size="PromotionGapScore",
                hover_name="Employee",
                title="Manager tenure vs. time since last promotion",
                labels={
                    "YearsWithCurrManager": "Years with current manager",
                    "YearsSinceLastPromotion": "Years since last promotion",
                },
            )
            st.plotly_chart(manager_chart, use_container_width=True)
        if department_column:
            team_summary = filtered.groupby(department_column).agg(
                Employees=("Employee", "count"),
                HighGapRate=("PromotionGapScore", lambda values: (values >= cutoff).mean() * 100),
                AverageOpportunityIndex=("RetentionOpportunityIndex", "mean"),
            ).reset_index()
            st.markdown("### Team-level signals")
            st.dataframe(team_summary.round(1).sort_values("HighGapRate", ascending=False), hide_index=True, use_container_width=True)

    with export:
        st.subheader("Download the analyzed file")
        st.write(
            "The export keeps your original columns and appends the derived scores, career cluster, "
            "promotion recommendation, retention opportunity, and rationale."
        )
        export_frame = filtered.sort_values(["PromotionGapScore", "RetentionOpportunityIndex"], ascending=False)
        csv_data = export_frame.to_csv(index=False).encode("utf-8")
        excel_data = download_excel(export_frame)
        download_columns = st.columns(2)
        download_columns[0].download_button(
            "Download CSV report",
            data=csv_data,
            file_name="career_progression_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )
        download_columns[1].download_button(
            "Download Excel report",
            data=excel_data,
            file_name="career_progression_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        st.markdown("### Full analyzed data")
        st.dataframe(export_frame, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
