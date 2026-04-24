import os

# === CONFIG ===
RAW_DIR = r"D:\Dataset\archive\raw_csv"


attack_map = {
    'u': 'udp',
    't': 'tcp',
    's': 'syn',
    'a': 'ack',
    'j': 'scan',
    'c': ''
}

def normalize_filename(filename):
    name, ext = os.path.splitext(filename)
    parts = name.split('.')

    if len(parts) < 2:
        return None

    index = int(parts[0])
    family = parts[1].lower()
    attack_code = parts[2].lower() if len(parts) > 2 else 'c'
    attack = attack_map.get(attack_code, attack_code)

    sample_id = f"sample{index:02d}"

    if family == 'benign':
        return f"{sample_id}_benign.csv"
    else:
        return f"{sample_id}_{family}_{attack}.csv"


# === EXECUTION ===
for file in os.listdir(RAW_DIR):
    if file.endswith(".csv"):
        new_name = normalize_filename(file)
        if new_name:
            old_path = os.path.join(RAW_DIR, file)
            new_path = os.path.join(RAW_DIR, new_name)

            if old_path != new_path:
                print(f"{file}  -->  {new_name}")
                os.rename(old_path, new_path)

print("\nRenaming complete.")
