# EDS_254176_Prieto
**Engineering Data Systems Pipeline — AIM-04: Sensor Drift Calibration**  
Course: Computer Programming 1 | Academic Year: 2026  
Student: Adriane Klint N. Prieto | ID: 254176

---

## Topic Assignment
| Field | Value |
|---|---|
| Student Number Last Digit | 6 → Pillar 6: AI & Predictive Maintenance |
| Surname First Letter | P → P–T → Topic Concept 04 |
| **Assigned Topic** | **AIM-04: Sensor Drift Calibration** |
| Dataset | Microsoft Azure Predictive Maintenance — PdM_telemetry.csv (Kaggle) |
| Unique Filter | `machineID <= 20` (machines 1–20 → 175,220 records) |

## Project Structure
```
EDS_254176_Prieto/
├── main.py                  # Full OOP data pipeline
├── requirements.txt         # Required Python libraries
├── README.md                # This file
├── data/
│   ├── dataset_original.csv # Filtered raw dataset (machines 1–20)
│   └── dataset_cleaned.csv  # Cleaned dataset with drift columns
└── outputs/
    ├── plot1_histogram.png              # Composite Drift Score distribution
    ├── plot2_boxplot.png                # Low vs High Drift groups
    ├── plot3_heatmap.png                # Pearson correlation heatmap
    ├── plot4_drift_per_machine.png      # Mean drift score per machine bar chart
    ├── animation1_rolling_mean.gif      # Animated rolling mean (Machine 1)
    └── animation2_scatter_cluster.gif   # Animated volt vs vibration scatter
```

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `PdM_telemetry.csv` (renamed to `dataset_original.csv`) in the `data/` folder,
   OR use the already-filtered file included.
3. Run the pipeline:
   ```bash
   python main.py
   ```
4. All outputs are saved to the `outputs/` folder automatically.

## Pipeline Modules
| # | Method | Description |
|---|--------|-------------|
| 1 | `ingest_data()` | Loads CSV, applies `machineID <= 20` unique filter |
| 2 | `clean_data()` | Removes duplicates/nulls, parses datetime, computes per-machine Sensor Drift Index and Composite Drift Score |
| 3 | `analyze_data()` | NumPy descriptive stats, skewness, IQR outlier detection, Pearson correlation, Low vs High Drift group comparison |
| 4 | `visualize_static()` | Histogram, Boxplot, Correlation Heatmap, Per-Machine Drift Bar Chart |
| 5 | `visualize_animated()` | Rolling mean GIF (Machine 1), Volt vs Vibration drift cluster GIF |

## Derived Variables
- **drift_volt / drift_rotate / drift_pressure / drift_vibration** — Per-machine normalized deviation from first-week baseline: `|reading − baseline_mean| / baseline_std`
- **composite_drift** — Mean of all four individual drift indices; represents overall sensor calibration degradation per record
