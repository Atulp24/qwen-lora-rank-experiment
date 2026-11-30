from pathlib import Path

home = Path.home()

target_files = {
    "adapter_model.safetensors",
    "adapter_config.json",
}

skip_folders = {
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
}

print("Searching your user folder...\n")

found = []

for file in home.rglob("*"):
    if not file.is_file():
        continue

    if any(part in skip_folders for part in file.parts):
        continue

    if file.name in target_files:
        found.append(file)
        print("Found:", file)

print("\n" + ("Files found!" if found else "No adapter files found."))