"""Check delivered files against the release manifest without network access."""

from hashlib import sha256
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "SHA256SUMS"


def main():
    expected = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        parts = PurePosixPath(path)
        if parts.is_absolute() or ".." in parts.parts or ":" in path or "\\" in path:
            raise ValueError("invalid relative path")
        p = (ROOT / parts).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or p in expected:
            raise ValueError("invalid or missing file " + path)
        expected.add(p)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("changed file " + path)
    if not expected:
        raise ValueError("empty manifest")
    print("All", len(expected), "listed files match. This is an integrity check only.")


if __name__ == "__main__":
    main()
