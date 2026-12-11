import shutil
from pathlib import Path

# Define the source and target
source_dir = Path("./checkpoints/Eval_CrossSubject")
archive_name = "my_evaluation_results"

# Consolidate all metrics into a temporary folder
temp_dir = Path("./temp_export")
temp_dir.mkdir(exist_ok=True)

for metrics_file in source_dir.rglob("*.csv"):
    # Copy to flat temp folder, renaming to avoid collisions if folders are named similarly
    new_name = f"{metrics_file.parent.name}_{metrics_file.name}"
    shutil.copy(metrics_file, temp_dir / new_name)

# Zip the consolidated results
shutil.make_archive(archive_name, 'zip', temp_dir)
print(f"Archive created: {archive_name}.zip")