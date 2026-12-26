"""Downloads the handbook pages this project uses, pinned to one version.

Source: the GitLab Handbook (https://gitlab.com/gitlab-com/content-sites/handbook), MIT licence.
"""

import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "3648f36ca0cbccf725678428a8d1e6a5fb123053"
API = "https://gitlab.com/api/v4/projects/gitlab-com%2Fcontent-sites%2Fhandbook/repository"
SECTIONS = ("people-group", "people-policies", "total-rewards", "finance", "it")
OUT = Path(__file__).parent.parent / "documents"


def main() -> None:
    for section in SECTIONS:
        shutil.rmtree(OUT / section, ignore_errors=True)
        url = f"{API}/archive.zip?sha={COMMIT}&path=content/handbook/{section}"
        with urllib.request.urlopen(url, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        count = 0
        for name in archive.namelist():
            if not name.endswith(".md"):
                continue
            relative = Path(name.split("content/handbook/", 1)[1])
            if ".." in relative.parts:
                raise ValueError(f"unexpected path in archive: {name}")
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
            count += 1
        print(f"{section}: {count} pages")
    with urllib.request.urlopen(f"{API}/files/LICENSE/raw?ref={COMMIT}", timeout=60) as response:
        (OUT / "LICENSE").write_bytes(response.read())


if __name__ == "__main__":
    main()
