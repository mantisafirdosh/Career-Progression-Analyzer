# Career Progression Analyzer

A Streamlit dashboard for analyzing promotion gaps, career stagnation, development needs, and retention opportunities from workforce data.

## Run locally

### Windows

Install Python 3.11 or newer, then open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run main.py
```

### macOS or Linux

Install Python 3.11 or newer, then open Terminal in this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run main.py
```

Streamlit will open the app at `http://localhost:8501`.

## Using the app

1. Upload a CSV, TSV, XLSX, XLS, XLSM, or ODS workforce file.
2. Select a worksheet if the file has multiple sheets.
3. Confirm or change the automatically detected column mappings.
4. Review the live career clusters, promotion-gap scores, and recommended actions.
5. Use the filters and thresholds to focus the review.
6. Download the filtered results as CSV or Excel.

The minimum fields are:

- Years at company
- Years in current role
- Years since last promotion
- Training times last year

Department, role, performance rating, attrition, total working years, and manager tenure improve the recommendations but are optional.

## Important note

This application is decision support, not an automatic employment decision. Review recommendations with employee context, manager input, company policy, and applicable employment regulations.