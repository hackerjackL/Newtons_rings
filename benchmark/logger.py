
import os
import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Union

class BenchmarkLogger:
    """
    Research-grade logger for tracking experiment results.
    Mimics Ultralytics style: creates runs/exp_name/ directory,
    saves results.csv, args.yaml, and supports plotting.
    """
    def __init__(self, project_root: str, name: str = "exp", config: Dict[str, Any] = None, save_dir: str = None):
        self.project_root = Path(project_root)
        self.name = name
        
        if save_dir:
            self.save_dir = Path(save_dir)
        else:
            self.save_dir = self._increment_path(self.project_root / "runs" / name)
            
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.csv_file = self.save_dir / "results.csv"
        self.config_file = self.save_dir / "args.json"
        
        # Save config
        if config:
            with open(self.config_file, 'w') as f:
                json.dump(config, f, indent=4)
        
        self.headers = []
        self.file_handle = None
        self.writer = None
        
        print(f"✅ Logging results to {self.save_dir}")

    def _increment_path(self, path: Path) -> Path:
        """Automatically increment path, e.g. runs/exp -> runs/exp2, runs/exp3..."""
        if not path.exists():
            return path
        i = 2
        while True:
            new_path = path.parent / f"{path.name}{i}"
            if not new_path.exists():
                return new_path
            i += 1

    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        """
        Log metrics to CSV.
        metrics: dict of {metric_name: value}
        """
        if step is not None:
            metrics = {"epoch": step, **metrics}
            
        # Initialize CSV on first log
        if not self.headers:
            self.headers = list(metrics.keys())
            self.file_handle = open(self.csv_file, 'w', newline='')
            self.writer = csv.DictWriter(self.file_handle, fieldnames=self.headers)
            self.writer.writeheader()
            self.file_handle.flush()
        
        # Check for new keys (shouldn't happen in standard loops but good for safety)
        # If new keys appear, we might ignore them or restart csv (complex), 
        # for now assume consistent keys.
        
        self.writer.writerow(metrics)
        self.file_handle.flush()

    def close(self):
        if self.file_handle:
            self.file_handle.close()

    def get_save_dir(self) -> str:
        return str(self.save_dir)
