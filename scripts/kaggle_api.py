#!/usr/bin/env python3
"""Minimal Kaggle API client (stdlib only) for competition data.

Usage:
  kaggle_api.py list <competition-ref> [out.json]
  kaggle_api.py get  <competition-ref> <file-name> <dest>
"""
import base64
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CRED = Path.home() / ".kaggle" / "kaggle.json"
BASE = "https://www.kaggle.com/api/v1/competitions/data"


def _headers():
    cred = json.loads(CRED.read_text())
    token = base64.b64encode(f"{cred['username']}:{cred['key']}".encode()).decode()
    return {"Authorization": "Basic " + token}


def _get(url):
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, resp.read()


def list_files(ref):
    files, token, page = [], None, 0
    while True:
        url = f"{BASE}/list/{ref}"
        if token:
            url += "?pageToken=" + urllib.parse.quote(token)
        status, body = _get(url)
        if status != 200:
            raise RuntimeError(f"list failed: {status} {body[:300]!r}")
        data = json.loads(body)
        files.extend(data.get("files", []))
        page += 1
        token = data.get("nextPageTokenNullable")
        if not token:
            break
    return files


def download(ref, name, dest):
    url = f"{BASE}/download/{ref}/" + urllib.parse.quote(name, safe="")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    return dest


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    ref = sys.argv[2]
    if cmd == "list":
        files = list_files(ref)
        out = sys.argv[3] if len(sys.argv) > 3 else None
        payload = json.dumps(files, indent=2)
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(payload)
            print(f"{len(files)} files -> {out}")
        else:
            for f in files:
                print(f"{f['totalBytes']:>12}  {f['name']}")
        return 0
    if cmd == "get":
        name, dest = sys.argv[3], sys.argv[4]
        path = download(ref, name, dest)
        print(f"saved {path} ({path.stat().st_size} bytes)")
        return 0
    print(f"unknown command: {cmd}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
