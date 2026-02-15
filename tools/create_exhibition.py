
import os
import json
import random
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def create_paper_exhibition():
    output_root = Path("paper_exhibition")
    samples_dir = output_root / "samples"
    os.makedirs(samples_dir, exist_ok=True)

    levels = ["easy", "medium", "hard"]
    
    # Updated selection criteria to match actual domain-specific label files
    selection_configs = [
        ("easy", "precision_mono", "Precision Mono", "Ideal physics model"),
        ("easy", "scientific_red", "Scientific RGB", "Standard lab setup"),
        ("medium", "precision_mono", "Center Offset A", "Moderate shift (A)"),
        ("medium", "scientific_red", "Center Offset B", "Moderate shift (B)"),
        ("hard", "cheap_microscope", "Extreme Noise/Blur", "Cheap optics & high noise"),
        ("hard", "scientific_red", "Structural Occlusion", "35% random occlusion")
    ]

    selected_data = []

    for level, domain, title, desc in selection_configs:
        root_dir = Path(f"out/benchmark_{level}")
        label_file = root_dir / "labels" / f"{domain}_test.jsonl"
        
        if not label_file.exists():
            print(f"Warning: Label file {label_file} not found. Skipping...")
            continue
            
        candidates = []
        with open(label_file, "r") as f:
            for line in f:
                item = json.loads(line)
                sim_params = item.get("sim_params", {})
                dx = float(sim_params.get("center_dx_px", 0.0))
                dy = float(sim_params.get("center_dy_px", 0.0))
                
                # Metadata for filtering/display
                meta = {
                    "domain": domain,
                    "center_x": 256.0 + dx,
                    "center_y": 256.0 + dy,
                    "target_m": float(sim_params.get("curvature_radius_m", -1)),
                    "image_rel": item.get("images", {}).get("srgb", item.get("image"))
                }
                
                # Apply level-specific heuristic filters
                if "Offset A" in title and (meta['center_x'] > 270 or meta['center_y'] > 270): continue
                if "Offset B" in title and (meta['center_x'] < 240 or meta['center_y'] < 240): continue
                
                candidates.append((root_dir / meta["image_rel"], meta, title, level))
        
        if candidates:
            # Pick one representative sample
            choice = random.choice(candidates)
            selected_data.append(choice)
            
            # Copy to samples folder
            img_path, meta, title, lv = choice
            ext = img_path.suffix
            safe_title = title.lower().replace(" ", "_").replace("/", "_")
            target_path = samples_dir / f"{lv}_{safe_title}{ext}"
            Image.open(img_path).save(target_path)
            print(f"Selected {title} from {lv} (Domain: {domain})")

    # --- Create Academic Montage ---
    if len(selected_data) < 6:
        print(f"Error: Only {len(selected_data)} samples selected. Need 6 for full matrix.")
        return

    # Academic-style plotting
    fig, axes = plt.subplots(3, 2, figsize=(12, 16), dpi=300)
    plt.subplots_adjust(wspace=0.08, hspace=0.25)

    for i, (img_path, meta, title, lv) in enumerate(selected_data):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        
        img = Image.open(img_path)
        ax.imshow(img)
        
        # Header: Level and Scenario
        ax.set_title(f"{lv.upper()}: {title}", fontsize=16, fontweight='bold', color='#2c3e50', pad=12)
        
        # Info Box (Bottom-left)
        info_str = f"R = {meta['target_m']:.3f}m\nDomain: {meta['domain']}\nCenter: ({int(meta['center_x'])}, {int(meta['center_y'])})"
        ax.text(15, 495, info_str, color='white', fontsize=11, 
                fontweight='medium', verticalalignment='bottom',
                bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.5'))
        
        # Challenge labels for Hard level
        if lv == "hard":
            challenge = "Occlusion 35%" if "Occlusion" in title else "High Noise/CA"
            ax.text(500, 15, challenge, color='yellow', fontsize=12, fontweight='bold',
                    horizontalalignment='right', verticalalignment='top',
                    bbox=dict(facecolor='red', alpha=0.6, edgecolor='none'))

        ax.axis('off')

    # Global Title
    plt.suptitle("Newton's Rings Metrology Benchmark: Multi-Level Data Exhibition", 
                 fontsize=22, fontweight='bold', y=0.95, color='#34495e')
    
    # Subtitle/Description
    fig.text(0.5, 0.92, "Showcasing progressively increasing complexity: from ideal lab conditions to extreme industrial perturbations.", 
             ha='center', fontsize=14, style='italic', color='#7f8c8d')

    montage_path = output_root / "dataset_montage.png"
    plt.savefig(montage_path, bbox_inches='tight', pad_inches=0.6)
    plt.close()
    
    print(f"\n--- SUCCESS ---")
    print(f"Exhibition directory: {output_root.absolute()}")
    print(f"Academic Montage: {montage_path.name}")
    print(f"Individual Samples: {len(list(samples_dir.glob('*.png')))} files")

if __name__ == "__main__":
    create_paper_exhibition()
