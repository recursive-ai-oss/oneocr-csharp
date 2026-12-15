"""Reads export.outline_eval's JSON on stdin and prints only its confidence section."""
import json
import sys

print(json.dumps(json.load(sys.stdin)["confidence"]))
