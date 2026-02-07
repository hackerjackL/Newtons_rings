
import os
import json
import pandas as pd
from pathlib import Path

def summarize_classical_results(runs_root, output_file):
    results = []
    runs_path = Path(runs_root)
    
    # Method mapping for display
    method_display = {
        "fourier_transform": "Fourier Transform (FTP)",
        "hough_transform": "Hough Transform",
        "phase_unwrapping": "Phase Unwrapping",
        "template_matching": "Template Matching",
        "wavelet_transform": "Wavelet Transform"
    }
    
    for method_dir in runs_path.iterdir():
        if not method_dir.is_dir(): continue
        
        method_name = method_display.get(method_dir.name, method_dir.name)
        
        for metrics_file in method_dir.glob("metrics_*.json"):
            mode = metrics_file.stem.split("_")[1] # metrics_raw.json -> raw
            
            with open(metrics_file, "r") as f:
                data = json.load(f)
                # Some metrics might be in 'metrics' or 'metrics_total'
                m = data.get("metrics") or data.get("metrics_total")
                
                if m:
                    results.append({
                        "Method": method_name,
                        "Mode": mode.upper(),
                        "MAE": round(m.get("mae", 0), 3),
                        "RMSE": round(m.get("rmse", 0), 3),
                        "R2": round(m.get("r2", 0), 3),
                        "MAPE": round(m.get("mape", 0), 3)
                    })
    
    if results:
        df = pd.DataFrame(results)
        # Sort by R2 descending
        df = df.sort_values(by=["R2", "MAE"], ascending=[False, True])
        df.to_csv(output_file, index=False)
        print(f"Summary saved to {output_file}")
        print(df.to_string(index=False))
    else:
        print("No results found to summarize.")

if __name__ == "__main__":
    summarize_classical_results("runs/benchmark_easy/classical", "runs/benchmark_easy/classical/classical_metrics_summary.csv")
