import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest


# ============ SETTINGS ============
base_dir = "."
router_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(d) and d != "venv"]

# Use only config.txt per router folder
FILES_TO_USE = ["config.txt"]

# Patterns that are unique per device or otherwise noisy across exports
UNIQUE_PATTERNS = [
    r"mac-address=\S+",
    r"serial-number=\S+",
    r"last-link-up-time=\S+",
    r"last-link-down-time=\S+",
    r"last-seen=\S+",
    # Junk header text seen in pasted exports (e.g., "TITLE serial number HDK08ZPP0Z7...")
    r"TITLE\s+serial\s+number\s+.*",
]

# Drop script blobs (routeros-diff parses /export-like configs; scripts often break it).
DROP_COMMAND_PATTERNS = [r"\bscript=", r"\bon-event=", r"\bsource="]

# Remove comment=... to reduce noisy diffs (set False if you want comments compared)
STRIP_COMMENTS = True

# Sections to ignore completely (site-unique/noisy)
IGNORE_SECTIONS = {
    "/ip route",
    "/ip firewall address-list",
}

VALID_COMMAND_PREFIXES = ("add", "set", "remove", "enable", "disable", "comment")


# ============ ML CLEANING ============
def sanitize_text_for_ml(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        lines.append(line)
    text = " ".join(lines)
    for pat in UNIQUE_PATTERNS:
        text = re.sub(pat, "", text)
    return text


# ============ DIFF-SAFE HELPERS ============
def unwrap_backslash_lines(text: str):
    out, buf = [], ""
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if buf:
            buf += line.lstrip()
        else:
            buf = line
        if buf.endswith("\\"):
            buf = buf[:-1]
            continue
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return out


def strip_comment_arg(cmd: str) -> str:
    cmd = re.sub(r'\scomment="[^"]*"', "", cmd)  # comment="..."
    cmd = re.sub(r"\scomment=\S+", "", cmd)      # comment=word
    return cmd.strip()


def should_drop_command(cmd: str) -> bool:
    s = cmd.strip()
    if not s:
        return True
    return any(re.search(p, s) for p in DROP_COMMAND_PATTERNS)


def is_probably_routeros_command(cmd: str) -> bool:
    s = cmd.strip()
    if not s:
        return False
    if s.startswith("/"):
        return True
    return s.startswith(VALID_COMMAND_PREFIXES)


def _dummy_ip_for_iface(iface: str) -> str:
    """
    Return a stable, valid IP/CIDR per interface name.

    routeros-diff uses /ip address 'address=' as a natural ID, so it must remain a
    valid IP and must be unique per row (otherwise rows collide and diffs break).
    """
    mapping = {
        "port1": "1.1.1.1/32",
        "port2": "2.2.2.2/32",
        "bridge1": "3.3.3.3/32",
        "BridgeWireless": "4.4.4.4/32",
        "wlan2": "5.5.5.5/32",
        "wlan3": "6.6.6.6/32",
    }
    return mapping.get((iface or "").strip(), "9.9.9.9/32")


def normalize_router_specific_fields(cmd: str, current_section: str) -> str:
    # Normalize per-router OVPN cert naming
    cmd = re.sub(r"\bcertificate=\S+", "certificate=__CERT__", cmd)

    # Normalize per-router identity name
    if current_section == "/system identity" and cmd.startswith("set "):
        cmd = re.sub(r"\bname=\S+", "name=__ROUTER__", cmd)

    # Normalize /ip address based on interface, so missing interface rows are detectable
    if current_section == "/ip address" and cmd.startswith("add "):
        m = re.search(r"\binterface=(\S+)", cmd)
        iface = m.group(1) if m else ""

        dummy_addr = _dummy_ip_for_iface(iface)   # e.g. 3.3.3.3/32
        dummy_net = dummy_addr.split("/")[0]      # e.g. 3.3.3.3

        cmd = re.sub(r"\baddress=\S+", f"address={dummy_addr}", cmd)
        cmd = re.sub(r"\bnetwork=\S+", f"network={dummy_net}", cmd)

    if STRIP_COMMENTS and not cmd.startswith("/"):
        cmd = strip_comment_arg(cmd)

    return cmd


def sanitize_line_for_diff(line: str) -> str:
    s = line.strip()
    if not s:
        return ""
    for pat in UNIQUE_PATTERNS:
        s = re.sub(pat, "", s)
    return s.strip()


def generate_diff_safe_rsc_from_folder(folder_path: str, header_label: str, output_filename: str):
    out_lines = [
        f"# {header_label}",
        "# Diff-safe config for routeros-diff. (Best with /export-like input.)",
    ]

    current_section = None
    ignore_current_section = False

    for fname in FILES_TO_USE:
        path = os.path.join(folder_path, fname)
        if not os.path.exists(path):
            continue

        section_tag = fname.replace(".txt", "").upper()
        out_lines.append(f"#{section_tag}")

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().strip()
        if not content:
            continue

        commands = unwrap_backslash_lines(content)

        for cmd in commands:
            cmd = cmd.strip()
            if not cmd:
                continue
            if should_drop_command(cmd):
                continue

            # Track RouterOS section headers like "/ip firewall filter"
            if cmd.startswith("/"):
                current_section = cmd
                ignore_current_section = any(
                    current_section == s or current_section.startswith(s + " ")
                    for s in IGNORE_SECTIONS
                )
                if not ignore_current_section:
                    out_lines.append(current_section)
                continue

            if ignore_current_section:
                continue

            if not is_probably_routeros_command(cmd):
                continue

            cmd = normalize_router_specific_fields(cmd, current_section or "")
            clean = sanitize_line_for_diff(cmd)
            if clean:
                out_lines.append(clean)

    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    print(f"✓ Wrote: {output_filename}")


# ============ ML OUTLIERS ============
documents, router_names = [], []

for d in router_dirs:
    combined = []
    for fname in FILES_TO_USE:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                combined.append(f.read())
    if not combined:
        continue

    documents.append(sanitize_text_for_ml("\n".join(combined)))
    router_names.append(d)

if not documents:
    raise SystemExit("No router documents found. Check folder structure.")

vectorizer = TfidfVectorizer(max_features=2000, lowercase=False)
X = vectorizer.fit_transform(documents)

model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
preds = model.fit_predict(X)
scores = model.decision_function(X)

results = pd.DataFrame({
    "router_folder": router_names,
    "anomaly_score": scores,
    "is_outlier": preds,
})
results.to_csv("mikrotik_audit_results.csv", index=False)
print("Saved mikrotik_audit_results.csv")

outlier_folders = results[results["is_outlier"] == -1]["router_folder"].tolist()
print("Outliers:", outlier_folders)


# ============ OUTLIERS -> CLEANED.RSC ============
for folder in outlier_folders:
    fp = os.path.join(base_dir, folder)
    if os.path.isdir(fp):
        generate_diff_safe_rsc_from_folder(fp, f"CLEANED FOR DIFF: {folder}", f"{folder}_cleaned.rsc")


# ============ GOLDEN ============
TARGET_FOLDER = "ST-3554"
golden_path = os.path.join(base_dir, TARGET_FOLDER)
if not os.path.isdir(golden_path):
    raise SystemExit(f"Folder not found: {golden_path}")

generate_diff_safe_rsc_from_folder(golden_path, f"GOLDEN CONFIG: {TARGET_FOLDER}", "ST-3554_golden_config.rsc")

print("Next (fix ST-0032 to golden):")
print("  routeros_diff ST-0032_cleaned.rsc ST-3554_golden_config.rsc > ST-0032_fix_to_golden.rsc")
