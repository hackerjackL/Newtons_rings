import os
import json
import pandas as pd
from pathlib import Path

def summarize_ml_results(run_dir):
    run_dir = Path(run_dir)
    records = []
    
    # Walk through ml results
    # Structure: runs/benchmark_easy/ml/{mode}/{feature}_{model}/results_*.json
    ml_root = run_dir / "ml"
    if ml_root.exists():
        for mode_dir in ml_root.iterdir():
            if not mode_dir.is_dir(): continue
            mode = mode_dir.name
            
            for exp_dir in mode_dir.iterdir():
                if not exp_dir.is_dir(): continue
                
                # Find result json
                json_files = list(exp_dir.glob("results_*.json"))
                if not json_files: continue
                
                with open(json_files[0], 'r') as f:
                    try:
                        data = json.load(f)
                        metrics = data.get("metrics_total", {})
                        
                        rec = {
                            "Method Type": "ML",
                            "Mode": mode,
                            "Feature": data.get("feature", "unknown"),
                            "Model": data.get("model", "unknown"),
                            "Use Physics": data.get("use_physics", False),
                            "MAPE (%)": metrics.get("mape", 0) * 100,
                            "R2 Score": metrics.get("r2", 0),
                            "RMSE": metrics.get("rmse", 0),
                            "MAE": metrics.get("mae", 0),
                            "Path": str(json_files[0])
                        }
                        records.append(rec)
                    except Exception as e:
                        print(f"Error reading {json_files[0]}: {e}")

    # Walk through classical results
    # Structure: runs/benchmark_easy/classical/{method}_{mode}_{physics}/metrics_{mode}.json
    classical_root = run_dir / "classical"
    if classical_root.exists():
        for exp_dir in classical_root.iterdir():
            if not exp_dir.is_dir(): continue
            
            # Exp dir name e.g. "ftp_rgb_physics"
            dir_name = exp_dir.name
            parts = dir_name.rsplit('_', 2)
            if len(parts) == 3:
                method, mode, phys_str = parts
            else:
                method, mode, phys_str = dir_name, "unknown", "unknown"
            
            json_files = list(exp_dir.glob("metrics_*.json"))
            if not json_files: continue
            
            with open(json_files[0], 'r') as f:
                try:
                    data = json.load(f)
                    # Handle nested metrics structure if needed (for classical)
                    if "metrics_total" in data:
                        metrics = data["metrics_total"]
                    else:
                        metrics = data.get("metrics", {})
                    
                    rec = {
                        "Method Type": "Classical",
                        "Mode": mode,
                        "Feature": method, # For classical, Feature is the method name
                        "Model": "-",
                        "Use Physics": data.get("use_physics", phys_str == "physics"),
                        "MAPE (%)": metrics.get("mape", 0) * 100,
                        "R2 Score": metrics.get("r2", 0),
                        "RMSE": metrics.get("rmse", 0),
                        "MAE": metrics.get("mae", 0),
                        "Path": str(json_files[0])
                    }
                    records.append(rec)
                except Exception as e:
                    print(f"Error reading {json_files[0]}: {e}")

    # Walk through DL results
    # Structure: runs/benchmark_easy/dl/{mode}/{model}_{mode}_{physics}/test_results.json
    dl_root = run_dir / "dl"
    if dl_root.exists():
        for mode_dir in dl_root.iterdir():
            if not mode_dir.is_dir(): continue
            mode = mode_dir.name
            
            for exp_dir in mode_dir.iterdir():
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
                            "Mode": mode,
                            "Feature": "-", # Backbone is the feature
                            "Model": config.get("model", exp_dir.name),
                            "Use Physics": config.get("use_physics", "physics" in exp_dir.name),
                            "MAPE (%)": metrics.get("mape", 0) * 100,
                            "R2 Score": metrics.get("r2", 0),
                            "RMSE": metrics.get("rmse", 0),
                            "MAE": metrics.get("mae", 0),
                            "Path": str(json_file)
                        }
                        records.append(rec)
                    except Exception as e:
                        print(f"Error reading {json_file}: {e}")

    if not records:
        print("No results found.")
        return

    df = pd.DataFrame(records)
    
    # Sort for better readability
    df = df.sort_values(by=["Method Type", "Mode", "MAPE (%)"], ascending=[True, True, True])
    
    # Save
    save_path = run_dir / "all_results_summary.csv"
    df.to_csv(save_path, index=False)
    print(f"Summary saved to {save_path}")
    print(df[["Method Type", "Mode", "Feature", "Model", "MAPE (%)", "R2 Score"]].to_string())

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize all benchmark results")
    parser.add_argument("--level", type=str, default="easy", choices=["easy", "medium", "hard"], help="Benchmark level")
    args = parser.parse_args()
    
    summarize_ml_results(f"runs/benchmark_{args.level}")
