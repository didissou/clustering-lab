# Clustering Lab — Advanced Data Mining Platform

**TP N°4 – FD1 – Data Mining**  
**Department:** IA & SD  
**Section:** 4 ING Software  

## Project Structure

```
clustering_lab/
├── app.py
├── requirements.txt
├── README.md
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Dataset.py
│   ├── 3_Preprocessing.py
│   ├── 4_Algorithms.py
│   ├── 5_Visualizations.py
│   ├── 6_Comparison.py
│   └── 7_Report.py
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── algorithms.py
│   ├── metrics.py
│   ├── visualizations.py
│   ├── report_generator.py
│   └── ui.py
└── data/
    ├── iris.csv
    ├── cars.csv
    └── Absenteeism_at_work.csv
```

## Installation & Execution

```bash
cd clustering_lab
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
