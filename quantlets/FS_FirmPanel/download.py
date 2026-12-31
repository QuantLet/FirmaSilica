"""Download from data.gov.ro (CKAN API): Ministry of Finance "Situații financiare" (financial statements),
the latest Trade Register (ONRC) firm snapshot and the matching nomenclatures.

Streaming download with resume (HTTP Range) and retries. Writes a manifest to date_firmsim/meta/manifest.csv.
Usage: python -m firmsim.download
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "date_firmsim"
API = "https://data.gov.ro/api/3/action/"
S = requests.Session()
S.headers["User-Agent"] = "firmsim-research/1.0"


def api(action, **params):
    for k in range(6):
        try:
            r = S.get(API + action, params=params, timeout=120)
            r.raise_for_status()
            return r.json()["result"]
        except Exception as e:  # noqa: BLE001
            print(f"  api {action} err {e}; retry {k}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(action)


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def fetch(url, dest: Path, expected=None):
    """Streaming download with resume. Returns the final size in bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (expected is None or dest.stat().st_size == expected):
        return dest.stat().st_size
    for attempt in range(30):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with S.get(url, headers=headers, stream=True, timeout=(30, 300)) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                total = r.headers.get("Content-Length")
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                got = part.stat().st_size
                if total is not None and mode == "ab" and got != have + int(total):
                    raise IOError("incomplete")
                if total is not None and mode == "wb" and got != int(total):
                    raise IOError("incomplete")
                break
        except Exception as e:  # noqa: BLE001
            print(f"  {dest.name}: {e}; retry {attempt}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError(f"failed {url}")
    part.rename(dest)
    return dest.stat().st_size


def mf_packages():
    res = api("package_search", q="situatii financiare", rows=200)["results"]
    return [p for p in res if p["name"].startswith("situatii_financiare")]


def latest_onrc():
    res = api("package_search", q="firme inregistrate registrul comertului", rows=500)["results"]
    res = [p for p in res if p["organization"]["name"] == "onrc" and p["name"].startswith("firme")]
    res.sort(key=lambda p: p["metadata_created"], reverse=True)
    firms = res[0]
    date_tag = re.search(r"(\d{2}-\d{2}-\d{4})", firms["name"]).group(1)
    nomenclatures = api("package_show", id=f"nomenclatoare-{date_tag}")
    return firms, nomenclatures


def main():
    (DATA / "meta").mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []
    for p in mf_packages():
        for r in p["resources"]:
            fn = r["url"].split("/")[-1]
            dest = DATA / "mf" / p["name"] / f"{r['id'][:8]}_{safe(fn)}"
            jobs.append((p, r, dest))
    firms, nomenclatures = latest_onrc()
    json.dump([firms, nomenclatures], open(DATA / "meta" / "onrc_packages.json", "w"), ensure_ascii=False, indent=1)
    for p in (nomenclatures, firms):
        for r in p["resources"]:
            dest = DATA / "onrc" / p["name"] / safe(r["url"].split("/")[-1])
            jobs.append((p, r, dest))
    # small files first
    jobs.sort(key=lambda j: j[1].get("size") or 0)
    for p, r, dest in jobs:
        size = r.get("size")
        print(f"-> {p['name']} / {r['name']} ({size})", flush=True)
        try:
            got = fetch(r["url"], dest, None)
            status = "ok"
        except Exception as e:  # noqa: BLE001
            got, status = None, f"error: {e}"
        rows.append(dict(package=p["name"], package_title=p["title"], resource_id=r["id"],
                         resource_name=r["name"], url=r["url"], ckan_size=size, bytes=got,
                         created=r.get("created"), last_modified=r.get("last_modified"),
                         local=str(dest.relative_to(ROOT)), status=status))
    with open(DATA / "meta" / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("DONE", sum(r["status"] == "ok" for r in rows), "/", len(rows))


if __name__ == "__main__":
    sys.exit(main())
