"""Prints the evaluation rows of an outline run's metrics.jsonl (success within 2% per set at each evaluation)."""
import json
import sys

for line in open(sys.argv[1]):
    d = json.loads(line)
    if "val" not in d:
        continue
    row = {"val_hard": d["val"]["all"]["success2"], "val_hard_fp": d["val"]["negatives"]["false_positive"]}
    for k, v in d["extra"].items():
        if v.get("all"):
            row[k] = round(v["all"]["success2"], 3)
        if k == "rf_dev" and v.get("pale_real"):
            row["rf_pale"] = round(v["pale_real"]["success2"], 3)
        if k in ("pale_synth_val",) and v.get("negatives"):
            row["pale_fp"] = round(v["negatives"]["false_positive"], 3)
    row["val_hard"] = round(row["val_hard"], 3)
    print(d["step"], row)
