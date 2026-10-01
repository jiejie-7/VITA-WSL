#!/usr/bin/env python3
"""Fetch the immutable official dependency; never patch NDQ or site-packages."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SHA = "8ccac7c5aa134422a2e3009be735d23cdf8ce2f8"
DIGEST = "66d1e376ec70d2f931f8f78179793e2ac9e105253ed1287df8baf8bdba8612c7"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--archive", type=Path)
    options = parser.parse_args()
    target = ROOT / "external/pymarl2"
    if target.exists() and not options.verify_existing:
        raise FileExistsError(f"Dependency already present: {target}; inspect rather than overwrite")
    payload = (options.archive.read_bytes() if options.archive else
               urllib.request.urlopen(f"https://codeload.github.com/hijkzzz/pymarl2/tar.gz/{SHA}", timeout=90).read())
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise RuntimeError("Dependency archive checksum mismatch")
    if not options.verify_existing:
        target.mkdir(parents=True)
    manifest = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts:
                continue
            if member.issym() or member.islnk() or ".." in parts:
                raise ValueError("Unsafe archive entry")
            member.name = str(Path(*parts))
            if member.isfile():
                data = archive.extractfile(member).read()
                expected = hashlib.sha256(data).hexdigest()
                manifest[member.name] = expected
                if options.verify_existing and hashlib.sha256((target / member.name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Upstream file differs from pinned archive: {member.name}")
            if not options.verify_existing:
                archive.extract(member, target)
    lock = dict(repository="https://github.com/hijkzzz/pymarl2", sha=SHA,
                archive_sha256=DIGEST, files=manifest)
    lock_path = ROOT / "configs/vita_qmix/pymarl2.lock.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    print(f"Installed official PyMARL2 {SHA}: {target}")


if __name__ == "__main__":
    main()
