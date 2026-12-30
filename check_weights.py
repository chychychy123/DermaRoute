"""Check the companion archive after extraction without importing PyTorch."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
lines = (root/'weights.sha256').read_text().splitlines()
for line in lines:
    expected, name = line.split()
    path = root/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Checksum mismatch: {name}')
print(f'PASS: {len(lines)} checkpoint files')
