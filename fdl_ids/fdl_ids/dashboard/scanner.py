"""Score-based file scanner. Extension alone never flags a file (avoids the old false positives)."""
import math
import os
from collections import Counter

COMPRESSED_MAGIC = (b"PK\x03\x04", b"\x89PNG", b"\xff\xd8\xff", b"%PDF", b"GIF8", b"\x1f\x8b",
                    b"Rar!", b"7z\xbc\xaf", b"ID3", b"OggS", b"RIFF")
EXEC_MAGIC = ((b"MZ", "Windows PE executable"), (b"\x7fELF", "ELF executable"),
              (b"\xcf\xfa\xed\xfe", "Mach-O executable"))
SUSPICIOUS = (b"powershell -enc", b"cmd.exe /c", b"/bin/sh -i", b"eval(base64", b"nc -e",
              b"mimikatz", b"WScript.Shell", b"CreateRemoteThread", b"VirtualAlloc")
DOC_EXT = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".txt", ".jpg", ".jpeg", ".png", ".csv"}
RUN_EXT = {".exe", ".scr", ".bat", ".cmd", ".js", ".vbs", ".ps1", ".com"}


def entropy(data: bytes) -> float:
    if not data:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def scan_bytes(name: str, data: bytes) -> dict:
    score, reasons = 0, []
    head = data[:8]
    ent = round(entropy(data[:1_000_000]), 3)
    packed_ok = any(data.startswith(m) for m in COMPRESSED_MAGIC)

    for magic, label in EXEC_MAGIC:
        if head.startswith(magic):
            score += 2
            reasons.append(f"{label} header")
            break
    hits = [s.decode() for s in SUSPICIOUS if s.lower() in data.lower()]
    if hits:
        score += min(2 * len(hits), 4)
        reasons.append("suspicious strings: " + ", ".join(hits))
    if ent > 7.2 and len(data) >= 2048 and not packed_ok:
        score += 2
        reasons.append(f"high entropy ({ent}) without a known compressed format")
    parts = os.path.basename(name).lower().split(".")
    if len(parts) >= 3 and "." + parts[-2] in DOC_EXT and "." + parts[-1] in RUN_EXT:
        score += 2
        reasons.append("double extension (document disguised as executable)")

    verdict = "malicious" if score >= 3 else "suspicious" if score == 2 else "clean"
    return {"file": name, "size": len(data), "entropy": ent, "score": score,
            "verdict": verdict, "reasons": reasons}
