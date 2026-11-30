from pathlib import Path

folders = [
    "adapters/rank4",
    "adapters/rank8",
    "data",
    "evaluation",
    "results",
    "scripts",
    "reports",
]

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)

print("Project folders created successfully!")

for folder in folders:
    print("Created:", folder)