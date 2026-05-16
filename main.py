"""
=============================================================================
Engineering Data Systems Pipeline — AIM-04: Sensor Drift Calibration
Course: Computer Programming 1 | Academic Year: 2026
Student: Adriane Klint N. Prieto | ID: 254176
Dataset: Microsoft Azure Predictive Maintenance — PdM_telemetry.csv (Kaggle)
Unique Filter: machineID <= 20 (machines 1–20 only → 175,220 records)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)


class SensorDriftPipeline:
    """
    OOP Pipeline for AIM-04: Sensor Drift Calibration Analysis.
    5 Modules: ingest_data, clean_data, analyze_data,
               visualize_static, visualize_animated
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_df   = None
        self.clean_df = None
        self.stats    = {}
        print("=" * 65)
        print("  AIM-04 Sensor Drift Calibration Analysis Pipeline")
        print("  Student: Adriane Klint N. Prieto | ID: 254176")
        print("=" * 65)

    # =========================================================================
    # MODULE 1: DATA INGESTION
    # =========================================================================
    def ingest_data(self):
        print("\n[1/5] INGESTING DATA...")
        try:
            df = pd.read_csv(self.filepath)
            print(f"  Loaded {len(df):,} total records.")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"File not found: {self.filepath}\n"
                "Ensure dataset_original.csv is in the data/ folder."
            )
        except Exception as e:
            raise RuntimeError(f"Could not load file: {e}")

        # UNIQUE FILTER (Prieto 254176):
        # Keep only machineID <= 20 (first 20 machines out of 100).
        # This isolates a specific fleet subset for sensor drift analysis,
        # ensuring no overlap with classmates using different machine ranges.
        try:
            self.raw_df = df[df["machineID"] <= 20].reset_index(drop=True)
            print(f"  Unique Filter: machineID <= 20 (machines 1–20)")
            print(f"  Records after filter: {len(self.raw_df):,}")
        except Exception as e:
            raise RuntimeError(f"Filter failed: {e}")

        self.raw_df.to_csv("data/dataset_original.csv", index=False)
        print("  Saved to data/dataset_original.csv")
        return self.raw_df

    # =========================================================================
    # MODULE 2: DATA CLEANING
    # =========================================================================
    def clean_data(self):
        print("\n[2/5] CLEANING DATA...")
        df = self.raw_df.copy()

        try:
            before = len(df)
            df.drop_duplicates(inplace=True)
            print(f"  Duplicates removed: {before - len(df)}")

            # Parse datetime and sort chronologically per machine
            df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
            before_null = len(df)
            df.dropna(subset=["datetime", "volt", "rotate",
                               "pressure", "vibration"], inplace=True)
            print(f"  Null rows removed: {before_null - len(df)}")

            # Coerce sensor columns to numeric
            for col in ["volt", "rotate", "pressure", "vibration"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df.sort_values(["machineID", "datetime"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            print(f"  Clean records remaining: {len(df):,}")

        except Exception as e:
            raise RuntimeError(f"Cleaning failed: {e}")

        # ── Derived Variables ─────────────────────────────────────────────────
        # Sensor Drift Index (SDI):
        # Rolling 24-hour deviation of each sensor from its machine baseline.
        # For each machine, baseline = mean of first 168 readings (first week).
        # SDI = |current_reading − baseline_mean| / baseline_std
        # A rising SDI over time indicates progressive sensor drift.

        sensor_cols = ["volt", "rotate", "pressure", "vibration"]
        drift_cols  = []

        for col in sensor_cols:
            drift_col = f"drift_{col}"
            drift_vals = np.zeros(len(df))

            for mid in df["machineID"].unique():
                try:
                    mask    = df["machineID"] == mid
                    readings = np.array(df.loc[mask, col])
                    baseline = readings[:168]          # first week = 168 hours
                    b_mean   = np.mean(baseline)
                    b_std    = np.std(baseline, ddof=1)
                    if b_std == 0:
                        b_std = 1e-6
                    drift_vals[mask.values] = np.abs(readings - b_mean) / b_std
                except Exception:
                    pass

            df[drift_col] = drift_vals
            drift_cols.append(drift_col)

        # Composite Drift Score (CDS):
        # Mean of all four individual drift indices.
        # Represents overall sensor calibration degradation of a machine.
        df["composite_drift"] = np.mean(
            np.array([df[c].values for c in drift_cols]), axis=0
        )

        self.clean_df = df
        self.clean_df.to_csv("data/dataset_cleaned.csv", index=False)
        print("  Derived: drift_volt, drift_rotate, drift_pressure, "
              "drift_vibration, composite_drift")
        print("  Saved to data/dataset_cleaned.csv")
        return self.clean_df

    # =========================================================================
    # MODULE 3: STATISTICAL ANALYSIS (NumPy)
    # =========================================================================
    def analyze_data(self):
        print("\n[3/5] PERFORMING STATISTICAL ANALYSIS...")
        df = self.clean_df
        stats = {}

        try:
            target_cols = ["volt", "rotate", "pressure", "vibration",
                           "composite_drift"]

            # ── Descriptive Statistics ──────────────────────────────────────
            desc = {}
            for col in target_cols:
                arr = np.array(df[col].dropna())
                desc[col] = {
                    "mean"    : np.mean(arr),
                    "median"  : np.median(arr),
                    "std"     : np.std(arr, ddof=1),
                    "variance": np.var(arr, ddof=1),
                    "min"     : np.min(arr),
                    "max"     : np.max(arr),
                }
            stats["descriptive"] = desc

            # ── Skewness (Fisher-Pearson adjusted) ──────────────────────────
            def skewness(arr):
                n = len(arr)
                m = np.mean(arr)
                s = np.std(arr, ddof=1)
                if s == 0 or n < 3:
                    return 0.0
                return (n / ((n - 1) * (n - 2))) * np.sum(((arr - m) / s) ** 3)

            stats["skewness"] = {
                col: skewness(np.array(df[col].dropna()))
                for col in target_cols
            }

            # ── IQR Outlier Detection ────────────────────────────────────────
            outliers = {}
            for col in target_cols:
                arr = np.array(df[col].dropna())
                Q1  = np.percentile(arr, 25)
                Q3  = np.percentile(arr, 75)
                IQR = Q3 - Q1
                low = Q1 - 1.5 * IQR
                up  = Q3 + 1.5 * IQR
                outliers[col] = {
                    "Q1"        : Q1,
                    "Q3"        : Q3,
                    "IQR"       : IQR,
                    "lower"     : low,
                    "upper"     : up,
                    "n_outliers": int(np.sum((arr < low) | (arr > up)))
                }
            stats["outliers"] = outliers

            # ── Pearson Correlation ──────────────────────────────────────────
            corr_cols   = ["volt", "rotate", "pressure",
                           "vibration", "composite_drift"]
            clean_num   = df[corr_cols].dropna()
            corr_matrix = np.corrcoef(clean_num.values.T)
            stats["correlation_matrix"] = corr_matrix
            stats["correlation_cols"]   = corr_cols

            # ── Comparative Group Analysis ───────────────────────────────────
            # High Drift (composite_drift > median) vs Low Drift groups.
            # Compares raw sensor behavior between drifting and stable machines.
            cd_arr     = np.array(df["composite_drift"])
            median_cd  = np.median(cd_arr)
            grp_low    = df[df["composite_drift"] <= median_cd]
            grp_high   = df[df["composite_drift"] >  median_cd]

            comp = {}
            for col in ["volt", "rotate", "pressure", "vibration"]:
                comp[col] = {
                    "low_mean" : np.mean(np.array(grp_low[col].dropna())),
                    "high_mean": np.mean(np.array(grp_high[col].dropna())),
                    "low_std"  : np.std(np.array(grp_low[col].dropna()),  ddof=1),
                    "high_std" : np.std(np.array(grp_high[col].dropna()), ddof=1),
                }
            stats["comparative"] = comp
            stats["median_cd"]   = median_cd

        except Exception as e:
            raise RuntimeError(f"Analysis failed: {e}")

        self.stats = stats
        self._print_summary()
        return stats

    def _print_summary(self):
        print("\n  ── DESCRIPTIVE STATISTICS ───────────────────────────────────")
        for col, v in self.stats["descriptive"].items():
            print(f"  {col:<20}  mean={v['mean']:>9.4f}  "
                  f"std={v['std']:>9.4f}  var={v['variance']:>12.4f}")
        print("\n  ── SKEWNESS ─────────────────────────────────────────────────")
        for col, v in self.stats["skewness"].items():
            print(f"  {col:<20}  skew={v:.4f}")
        print("\n  ── OUTLIER DETECTION (IQR) ──────────────────────────────────")
        for col, v in self.stats["outliers"].items():
            print(f"  {col:<20}  IQR={v['IQR']:>8.3f}  "
                  f"outliers={v['n_outliers']:>6,}")
        print(f"\n  Composite Drift split (median): {self.stats['median_cd']:.4f}")
        print("\n  ── COMPARATIVE: LOW vs HIGH DRIFT GROUP ─────────────────────")
        for col, v in self.stats["comparative"].items():
            print(f"  {col:<20}  "
                  f"Low Mean={v['low_mean']:>9.3f}  "
                  f"High Mean={v['high_mean']:>9.3f}")

    # =========================================================================
    # MODULE 4: STATIC VISUALIZATIONS (4 plots)
    # =========================================================================
    def visualize_static(self):
        print("\n[4/5] GENERATING STATIC VISUALIZATIONS...")
        df  = self.clean_df

        BG  = "#0d1117"
        PAN = "#161b22"
        C1  = "#58a6ff"
        C2  = "#f78166"
        C3  = "#3fb950"
        C4  = "#d2a8ff"
        TXT = "#e6edf3"
        BDR = "#30363d"

        def style_ax(ax, fig):
            fig.patch.set_facecolor(BG)
            ax.set_facecolor(PAN)
            ax.tick_params(colors=TXT)
            for spine in ax.spines.values():
                spine.set_edgecolor(BDR)

        # ── Plot 1: Histogram of Composite Drift Score ────────────────────
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        style_ax(ax1, fig1)
        arr = np.array(df["composite_drift"].dropna())
        ax1.hist(arr, bins=50, color=C1, edgecolor=BG, alpha=0.85)
        ax1.axvline(np.mean(arr),   color=C2, linestyle="--", linewidth=2,
                    label=f"Mean = {np.mean(arr):.4f}")
        ax1.axvline(np.median(arr), color=C3, linestyle=":",  linewidth=2,
                    label=f"Median = {np.median(arr):.4f}")
        ax1.set_title(
            "Distribution of Composite Sensor Drift Score\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax1.set_xlabel("Composite Drift Score (normalized)", color=TXT)
        ax1.set_ylabel("Frequency", color=TXT)
        ax1.legend(facecolor=PAN, labelcolor=TXT)
        plt.tight_layout()
        fig1.savefig("outputs/plot1_histogram.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig1)
        print("  Saved: outputs/plot1_histogram.png")

        # ── Plot 2: Boxplot — Low Drift vs High Drift Groups ──────────────
        median_cd = self.stats["median_cd"]
        low_grp   = df[df["composite_drift"] <= median_cd]["composite_drift"].values
        high_grp  = df[df["composite_drift"] >  median_cd]["composite_drift"].values

        fig2, ax2 = plt.subplots(figsize=(9, 6))
        style_ax(ax2, fig2)
        bp = ax2.boxplot(
            [low_grp, high_grp],
            labels=["Low Drift Group", "High Drift Group"],
            patch_artist=True,
            medianprops=dict(color=C2, linewidth=2.5),
            whiskerprops=dict(color=TXT),
            capprops=dict(color=TXT),
            flierprops=dict(marker="o", color=C3, alpha=0.3,
                            markersize=2)
        )
        bp["boxes"][0].set_facecolor("#1e3a5f")
        bp["boxes"][1].set_facecolor("#3b1f2b")
        for box in bp["boxes"]:
            box.set_edgecolor(C1)
        ax2.set_title(
            "Boxplot: Low Drift vs High Drift Groups\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax2.set_ylabel("Composite Drift Score", color=TXT)
        plt.tight_layout()
        fig2.savefig("outputs/plot2_boxplot.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig2)
        print("  Saved: outputs/plot2_boxplot.png")

        # ── Plot 3: Pearson Correlation Heatmap ───────────────────────────
        corr_cols   = self.stats["correlation_cols"]
        corr_matrix = self.stats["correlation_matrix"]

        fig3, ax3 = plt.subplots(figsize=(9, 7))
        style_ax(ax3, fig3)
        im = ax3.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        cbar = plt.colorbar(im, ax=ax3)
        cbar.ax.yaxis.set_tick_params(color=TXT)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TXT)
        ax3.set_xticks(range(len(corr_cols)))
        ax3.set_yticks(range(len(corr_cols)))
        ax3.set_xticklabels(corr_cols, rotation=35, ha="right",
                             color=TXT, fontsize=9)
        ax3.set_yticklabels(corr_cols, color=TXT, fontsize=9)
        for i in range(len(corr_cols)):
            for j in range(len(corr_cols)):
                val = corr_matrix[i, j]
                ax3.text(j, i, f"{val:.2f}", ha="center", va="center",
                         color="white" if abs(val) > 0.4 else "#888",
                         fontsize=8)
        ax3.set_title(
            "Pearson Correlation Heatmap — Sensor Variables\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        fig3.savefig("outputs/plot3_heatmap.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig3)
        print("  Saved: outputs/plot3_heatmap.png")

        # ── Plot 4: Per-Machine Mean Drift Bar Chart ──────────────────────
        machine_drift = (
            df.groupby("machineID")["composite_drift"]
            .mean()
            .reset_index()
            .sort_values("composite_drift", ascending=False)
        )

        fig4, ax4 = plt.subplots(figsize=(12, 5))
        style_ax(ax4, fig4)
        colors = [C2 if v > np.mean(machine_drift["composite_drift"].values)
                  else C1
                  for v in machine_drift["composite_drift"].values]
        ax4.bar(
            machine_drift["machineID"].astype(str),
            machine_drift["composite_drift"].values,
            color=colors, edgecolor=BG, alpha=0.85
        )
        ax4.axhline(
            np.mean(machine_drift["composite_drift"].values),
            color=C3, linestyle="--", linewidth=1.5,
            label=f"Fleet mean = "
                  f"{np.mean(machine_drift['composite_drift'].values):.3f}"
        )
        ax4.set_title(
            "Mean Composite Drift Score per Machine (Machines 1–20)\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax4.set_xlabel("Machine ID", color=TXT)
        ax4.set_ylabel("Mean Composite Drift Score", color=TXT)
        ax4.legend(facecolor=PAN, labelcolor=TXT)
        plt.tight_layout()
        fig4.savefig("outputs/plot4_drift_per_machine.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig4)
        print("  Saved: outputs/plot4_drift_per_machine.png")

    # =========================================================================
    # MODULE 5: ANIMATED VISUALIZATIONS (2 GIFs)
    # =========================================================================
    def visualize_animated(self):
        print("\n[5/5] GENERATING ANIMATED VISUALIZATIONS...")
        df  = self.clean_df
        BG  = "#0d1117"
        PAN = "#161b22"
        C1  = "#58a6ff"
        C2  = "#f78166"
        C3  = "#3fb950"
        TXT = "#e6edf3"
        BDR = "#30363d"

        # ── Animation 1: Rolling Mean of Composite Drift (Machine 1) ─────
        # Sample machine 1 for clarity — shows drift trend over the year
        m1  = df[df["machineID"] == 1].sort_values("datetime")
        arr = np.array(m1["composite_drift"].values)[:500]
        win = 24   # 24-hour rolling window
        roll = np.convolve(arr, np.ones(win) / win, mode="valid")
        x_raw  = np.arange(len(arr))
        x_roll = np.arange(win - 1, len(arr))

        fig_a, ax_a = plt.subplots(figsize=(11, 5))
        fig_a.patch.set_facecolor(BG)
        ax_a.set_facecolor(PAN)
        ax_a.tick_params(colors=TXT)
        for sp in ax_a.spines.values():
            sp.set_edgecolor(BDR)
        ax_a.plot(x_raw, arr, color="#30363d", linewidth=0.8,
                  alpha=0.5, label="Raw Drift Score")
        line_m, = ax_a.plot([], [], color=C1, linewidth=2.2,
                             label=f"Rolling Mean ({win}h window)")
        ax_a.set_xlim(0, len(arr))
        ax_a.set_ylim(max(0, arr.min() - 0.1), arr.max() + 0.2)
        ax_a.set_title(
            "Animated Rolling Mean — Composite Drift Score (Machine 1)\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax_a.set_xlabel("Hour Index", color=TXT)
        ax_a.set_ylabel("Composite Drift Score", color=TXT)
        ax_a.legend(facecolor=PAN, labelcolor=TXT)

        def init_a():
            line_m.set_data([], [])
            return (line_m,)

        def update_a(frame):
            line_m.set_data(x_roll[:frame + 1], roll[:frame + 1])
            return (line_m,)

        anim1 = animation.FuncAnimation(
            fig_a, update_a, frames=min(len(roll), 200),
            init_func=init_a, blit=True, interval=30
        )
        anim1.save("outputs/animation1_rolling_mean.gif",
                   writer="pillow", fps=25, dpi=110)
        plt.close(fig_a)
        print("  Saved: outputs/animation1_rolling_mean.gif")

        # ── Animation 2: Scatter Reveal — Volt vs Vibration (Drift Color) ─
        from matplotlib.patches import Patch

        sample = df.sample(n=min(2000, len(df)),
                           random_state=42).reset_index(drop=True)
        median_cd  = self.stats["median_cd"]
        volt_vals  = sample["volt"].values
        vib_vals   = sample["vibration"].values
        colors_arr = np.where(
            sample["composite_drift"].values > median_cd, C2, C1
        )
        n    = len(volt_vals)
        step = max(1, n // 60)

        fig_b, ax_b = plt.subplots(figsize=(10, 6))
        fig_b.patch.set_facecolor(BG)
        ax_b.set_facecolor(PAN)
        ax_b.tick_params(colors=TXT)
        for sp in ax_b.spines.values():
            sp.set_edgecolor(BDR)
        ax_b.set_xlim(volt_vals.min() - 5, volt_vals.max() + 5)
        ax_b.set_ylim(vib_vals.min()  - 2, vib_vals.max()  + 2)
        ax_b.set_title(
            "Animated Scatter: Voltage vs Vibration — Drift Cluster Analysis\n"
            "Prieto | 254176",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax_b.set_xlabel("Voltage (V)", color=TXT)
        ax_b.set_ylabel("Vibration", color=TXT)
        legend_elements = [
            Patch(facecolor=C1, label="Low Drift"),
            Patch(facecolor=C2, label="High Drift"),
        ]
        ax_b.legend(handles=legend_elements, facecolor=PAN, labelcolor=TXT)

        scat       = ax_b.scatter([], [], s=18, alpha=0.6)
        frame_text = ax_b.text(0.02, 0.96, "", transform=ax_b.transAxes,
                               color=TXT, fontsize=9, va="top")

        frames_b = list(range(step, n + 1, step))
        if not frames_b or frames_b[-1] < n:
            frames_b.append(n)

        def init_b():
            scat.set_offsets(np.empty((0, 2)))
            scat.set_color([])
            frame_text.set_text("")
            return scat, frame_text

        def update_b(i):
            idx = frames_b[i]
            scat.set_offsets(
                np.column_stack([volt_vals[:idx], vib_vals[:idx]])
            )
            scat.set_color(colors_arr[:idx])
            frame_text.set_text(f"Records: {idx}/{n}")
            return scat, frame_text

        anim2 = animation.FuncAnimation(
            fig_b, update_b, frames=len(frames_b),
            init_func=init_b, blit=True, interval=60
        )
        anim2.save("outputs/animation2_scatter_cluster.gif",
                   writer="pillow", fps=15, dpi=110)
        plt.close(fig_b)
        print("  Saved: outputs/animation2_scatter_cluster.gif")

    # =========================================================================
    # RUN FULL PIPELINE
    # =========================================================================
    def run(self):
        self.ingest_data()
        self.clean_data()
        self.analyze_data()
        self.visualize_static()
        self.visualize_animated()
        print("\n" + "=" * 65)
        print("  PIPELINE COMPLETE — check your outputs/ folder!")
        print("=" * 65)


if __name__ == "__main__":
    pipeline = SensorDriftPipeline(filepath="data/dataset_original.csv")
    pipeline.run()
