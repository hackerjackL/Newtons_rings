import os
import json
import pandas as pd
from pathlib import Path

def summarize_final_matrix(run_dir):
    run_dir = Path(run_dir)
    records = []
    
    # 1. Process DL Results
    dl_root = run_dir / "dl"
    if dl_root.exists():
        for exp_dir in dl_root.iterdir():
            if not exp_dir.is_dir(): continue
            
            json_file = exp_dir / "test_results.json"
            if not json_file.exists(): continue
            
            with open(json_file, 'r') as f:
                try:
                    data = json.load(f)
                    metrics = data.get("metrics", {})
                    config = data.get("config", {})
                    
                    rec = {
                        "Method Type": "DL",
                        "Model": config.get("model", exp_dir.name.replace("_decoupled", "")),
                        "MAPE (%)": metrics.get("mape", 0) * 100,
                        "R2 Score": metrics.get("r2", 0),
                        "MAE (m)": metrics.get("mae", 0),
                        "RMSE (m)": metrics.get("rmse", 0)
                    }
                    records.append(rec)
                except Exception as e:
                    print(f"Error reading {json_file}: {e}")

    # 2. Process ML Results
    ml_root = run_dir / "ml"
    if ml_root.exists():
        for exp_dir in ml_root.iterdir():
            if not exp_dir.is_dir(): continue
            
            json_files = list(exp_dir.glob("results_*.json"))
            if not json_files: continue
            
            with open(json_files[0], 'r') as f:
                try:
                    data = json.load(f)
                    metrics = data.get("metrics_total", {})
                    
                    rec = {
                        "Method Type": "ML",
                        "Model": data.get("model", exp_dir.name),
                        "MAPE (%)": metrics.get("mape", 0) * 100,
                        "R2 Score": metrics.get("r2", 0),
                        "MAE (m)": metrics.get("mae", 0),
                        "RMSE (m)": metrics.get("rmse", 0)
                    }
                    records.append(rec)
                except Exception as e:
                    print(f"Error reading {json_files[0]}: {e}")

    # 3. Process Classical Results
    classical_root = run_dir / "classical"
    if classical_root.exists():
        for exp_dir in classical_root.iterdir():
            if not exp_dir.is_dir(): continue
            
            json_files = list(exp_dir.glob("metrics_*.json"))
            if not json_files: continue
            
            with open(json_files[0], 'r') as f:
                try:
                    data = json.load(f)
                    metrics = data.get("metrics_total", data.get("metrics", {}))
                    
                    rec = {
                        "Method Type": "Classical",
                        "Model": exp_dir.name.upper(),
                        "MAPE (%)": metrics.get("mape", 0) * 100,
                        "R2 Score": metrics.get("r2", 0),
                        "MAE (m)": metrics.get("mae", 0),
                        "RMSE (m)": metrics.get("rmse", 0)
                    }
                    records.append(rec)
                except Exception as e:
                    print(f"Error reading {json_files[0]}: {e}")

    if not records:
        print("No completed results found yet.")
        return

    df = pd.DataFrame(records)
    df = df.sort_values(by=["MAPE (%)"], ascending=True)
    
    print("\n" + "="*60)
    print("      NEWTON RINGS - FINAL MATRIX RESULTS (DECOUPLED)")
    print("="*60)
    print(df.to_string(index=False, formatters={
        "MAPE (%)": "{:,.2f}%".format,
        "R2 Score": "{:,.4f}".format,
        "MAE (m)": "{:,.4f}".format,
        "RMSE (m)": "{:,.4f}".format
    }))
    print("="*60)
    
    save_path = run_dir / "summary_table.csv"
    df.to_csv(save_path, index=False)
    print(f"Summary table saved to: {save_path}")

if __name__ == "__main__":
    summarize_final_matrix("runs/final_matrix_20k")
