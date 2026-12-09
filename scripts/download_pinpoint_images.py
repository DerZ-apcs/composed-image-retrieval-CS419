"""Multi-threaded downloader for PinPoint corpus images from Pinterest CDN."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.error
import urllib.request


def signature_to_url(signature: str) -> str:
    """Convert a Pinterest image signature to its 736x CDN URL."""
    sig = signature.strip()
    return f"https://i.pinimg.com/736x/{sig[:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def _download_one(sig: str, out_dir: Path, timeout: float = 15.0) -> tuple[str, bool, str]:
    dest = out_dir / f"{sig}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return sig, True, "cached"

    url = signature_to_url(sig)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (CS419-CIR-Research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            return sig, False, "empty"
        dest.write_bytes(data)
        return sig, True, "downloaded"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return sig, False, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PinPoint images from Pinterest CDN.")
    parser.add_argument("--pinpoint-root", default="data/pinpoint")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Optional max images (0 = all)")
    args = parser.parse_args()

    root = Path(args.pinpoint_root)
    sig_file = root / "index_signatures.txt"
    if not sig_file.exists():
        raise FileNotFoundError(
            f"{sig_file} not found. Clone https://github.com/pinterest/pinpoint-dataset into {root} first."
        )

    signatures = [line.strip() for line in sig_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        signatures = signatures[: args.limit]

    out_dir = root / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    cached = 0
    failed = 0
    total = len(signatures)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_download_one, sig, out_dir) for sig in signatures]
        for idx, fut in enumerate(as_completed(futures), start=1):
            _, success, status = fut.result()
            if success:
                ok += 1
                if status == "cached":
                    cached += 1
            else:
                failed += 1
            if idx % 1000 == 0 or idx == total:
                print(f"[{idx}/{total}] ok={ok} (cached={cached}), failed={failed}")


if __name__ == "__main__":
    main()
