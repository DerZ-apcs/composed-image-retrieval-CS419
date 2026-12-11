"""Google Colab helpers: Drive shortcut to the shared CIR_Project folder, Kaggle auth and downloads.

Only imported from the notebooks in notebooks/p4/. Secrets are read with
``google.colab.userdata`` inside the notebook and passed in; nothing is printed or stored in git.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

CIR_PROJECT_FOLDER_ID = "1YZ2K1FAVIA6KytYLq7y20OCqBL7BLuGu"
MYDRIVE = Path("/content/drive/MyDrive")

KAGGLE_DATASETS = {
    "cirr": "ldthinhder/cs419-cirr",
    "magicbrush": "ldthinhder/magicbrush-cir-triplets",
    "ip2p": "ldthinhder/ip2p-cir-triplets-50k",
    "lasco": "ldthinhder/lasco-cir-triplets-50k",
}


def mount_drive(force: bool = False) -> None:
    from google.colab import drive

    drive.mount("/content/drive", force_remount=force)


def ensure_drive_shortcut(name: str = "CIR_Project", folder_id: str = CIR_PROJECT_FOLDER_ID) -> Path:
    """Make /content/drive/MyDrive/<name> point at the shared folder (creates a Drive shortcut once).

    A folder that is only "Shared with me" is not visible under MyDrive in Colab;
    a shortcut in My Drive makes it visible. Needs a one-time Google auth popup.
    """
    target = MYDRIVE / name
    if not MYDRIVE.exists():
        mount_drive()
    if target.exists():
        print(f"{target} already available")
        return target

    from google.colab import auth
    from googleapiclient.discovery import build

    auth.authenticate_user()
    svc = build("drive", "v3")
    folder = svc.files().get(fileId=folder_id, fields="id,name,mimeType", supportsAllDrives=True).execute()
    if folder["mimeType"] != "application/vnd.google-apps.folder":
        raise RuntimeError(f"{folder_id} is not a folder: {folder}")
    query = (f"name = '{name}' and 'root' in parents and trashed = false and "
             "mimeType = 'application/vnd.google-apps.shortcut'")
    existing = svc.files().list(q=query, fields="files(id,shortcutDetails)").execute().get("files", [])
    if not any(f.get("shortcutDetails", {}).get("targetId") == folder_id for f in existing):
        svc.files().create(body={
            "name": name,
            "mimeType": "application/vnd.google-apps.shortcut",
            "parents": ["root"],
            "shortcutDetails": {"targetId": folder_id},
        }, fields="id").execute()
        print(f"Created My Drive shortcut '{name}' -> shared folder '{folder['name']}'")
    mount_drive(force=True)
    if not target.exists():
        raise RuntimeError(f"Shortcut created but {target} is not visible yet; re-run this cell in a minute")
    return target


def project_dirs(root: Path) -> dict[str, Path]:
    dirs = {k: root / k for k in ("checkpoints", "outputs", "submissions")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_kaggle(username: str, key: str) -> None:
    """Write ~/.kaggle/kaggle.json (chmod 600) and export env vars for the kaggle CLI.

    Handles accidental JSON paste into KAGGLE_KEY, surrounding whitespace/quotes,
    and Kaggle's newer KGAT_ API token format.
    """
    username = (username or "").strip().strip('"').strip("'")
    key = (key or "").strip().strip('"').strip("'")
    if key.startswith("{"):
        try:
            parsed = json.loads(key)
            username = str(parsed.get("username", username)).strip()
            key = str(parsed.get("key", key)).strip()
        except Exception:
            pass
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key
    if key.startswith("KGAT_"):
        os.environ["KAGGLE_API_TOKEN"] = key
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"username": username, "key": key}), encoding="utf-8")
    cfg.chmod(0o600)


def kaggle_download(slug: str, dest: str | Path) -> Path:
    """Download + unzip a Kaggle dataset once (a .complete marker skips repeats)."""
    dest = Path(dest)
    marker = dest / ".complete"
    if marker.exists():
        print(f"{slug}: already in {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} -> {dest} ...", flush=True)
    res = subprocess.run(
        ["kaggle", "datasets", "download", slug, "-p", str(dest), "--unzip", "-q"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"kaggle download failed for {slug} (rc={res.returncode}): {detail}")
    marker.write_text(slug, encoding="utf-8")
    return dest


def download_datasets(names: list[str], data_root: str | Path = "data") -> dict[str, Path]:
    return {n: kaggle_download(KAGGLE_DATASETS[n], Path(data_root) / n) for n in names}
