"""Download everyone's EEG from OpenNeuro dataset ds007169 (licence: CC0, public domain).

18 people, 442 MB in total. An EEG recording here is several small files that belong together:
  .eeg          the voltages themselves, as raw numbers        (about 23 MB)
  .vhdr         the header: electrode names, sampling rate, how to read the .eeg
  .vmrk         markers written by the EEG software
  events.tsv    what was on screen and when: our labels
  channels.tsv  what each channel is
Run:  uv run python 01_download.py      (safe to re-run, it skips finished files)
"""
import http.client
import re
import time
import urllib.request
from pathlib import Path

SERVER = "https://s3.amazonaws.com/openneuro.org/"
DATA = Path(__file__).parent / "data"


def fetch(url, tries=5):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except (OSError, http.client.HTTPException):      # the server sometimes hangs up: wait, then try again
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def list_files():
    """(name on the server, size in bytes) for each person's eeg folder, plus the column guide."""
    page = fetch(f"{SERVER}?list-type=2&prefix=ds007169/").decode()
    assert "<IsTruncated>false" in page, "the server sent only part of the file list"
    files = re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page)
    # Matching "sub-XXX/eeg/" right after the dataset name keeps out heart, pupil and sourcedata files.
    wanted = r"ds007169/(sub-\d+/eeg/[^/]+|task-nback_events\.json)"
    return [(key, int(size)) for key, size in files if re.fullmatch(wanted, key)]


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    files = list_files()
    missing = [(k, s) for k, s in files if not ((p := DATA / Path(k).name).exists() and p.stat().st_size == s)]
    print(f"{len(files)} files, {sum(s for _, s in files) / 1e6:.0f} MB in total; "
          f"{sum(s for _, s in missing) / 1e6:.0f} MB still to download")
    for key, size in missing:
        path = DATA / Path(key).name
        path.write_bytes(fetch(SERVER + key))
        assert path.stat().st_size == size, f"incomplete: {path.name}"
        print(f"{size / 1e6:7.3f} MB  {path.name}")
    people = {Path(k).name[:7] for k, _ in files if "/eeg/" in k}
    print(f"done: {len(people)} people")
