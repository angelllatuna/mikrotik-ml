import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest

# 1. Build a corpus: one "document" per router folder
# Run this script inside: C:\Users\User\mikrotik-ml
# and put your router folders there (ST-0001, ST-0002, ...)
base_dir = "."
router_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(d) and d != "venv"]

documents = []
router_names = []

# which text files to use from each router folder
FILES_TO_USE = ["config.txt", "ip_route.txt", "users.txt", "interface_status.txt", "dhcp_print.txt"]

# patterns to remove things that are unique per device (MAC, serial, timestamps)
# (we keep IPs for now so there is enough text)
UNIQUE_PATTERNS = [
    # r"\b\d{1,3}(\.\d{1,3}){3}/\d{1,2}\b",  # IPv4 with mask
    # r"\b\d{1,3}(\.\d{1,3}){3}\b",          # IPv4
    r"mac-address=\S+",
    r"serial-number=\S+",
    r"last-link-up-time=\S+",
    r"last-link-down-time=\S+",
    r"last-seen=\S+",
]

def sanitize_text(text: str) -> str:
    # keep comment lines (for now) so we don't lose too much text
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        lines.append(line)
    text = " ".join(lines)

    # remove unique-like patterns
    for pat in UNIQUE_PATTERNS:
        text = re.sub(pat, "", text)

    return text

for d in router_dirs:
    combined = []
    for fname in FILES_TO_USE:
        path = os.path.join(d, fname)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                combined.append(f.read())
    if not combined:
        continue  # skip folders with nothing

    raw_text = "\n".join(combined)
    clean_text = sanitize_text(raw_text)

    documents.append(clean_text)
    router_names.append(d)

print("Routers found:", router_names)
print("Number of documents:", len(documents))
print("Sample text (first 300 chars):", documents[0][:300] if documents else "NO DOCUMENTS")

if not documents:
    raise SystemExit("No router documents found. Check that your router folders are in C:\\Users\\User\\mikrotik-ml.")

# 2. TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=2000, lowercase=False)
X = vectorizer.fit_transform(documents)

# 3. Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.02,  # ~2% routers flagged
    random_state=42,
)
predictions = model.fit_predict(X)  # 1 = normal, -1 = outlier
scores = model.decision_function(X)  # lower = more anomalous

# 4. Save results
results = pd.DataFrame({
    "router_folder": router_names,
    "anomaly_score": scores,
    "is_outlier": predictions,
})

outliers = results[results["is_outlier"] == -1].sort_values(by="anomaly_score")
print("Outliers (weird routers):")
print(outliers)

results.to_csv("mikrotik_audit_results.csv", index=False)
print("\nSaved mikrotik_audit_results.csv")
