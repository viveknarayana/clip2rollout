"""Download the pinned Apache-2.0 Panda model and its referenced meshes."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree

REVISION = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
SOURCE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/franka_emika_panda/"
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def main():
    target = ASSETS / "panda"
    if target.exists():
        raise SystemExit(f"Model folder already exists: {target}")

    with TemporaryDirectory(dir=ASSETS) as temporary:
        folder = Path(temporary) / "panda"
        (folder / "assets").mkdir(parents=True)

        def download(name):
            with urlopen(SOURCE + name, timeout=30) as response, (folder / name).open("wb") as file:
                shutil.copyfileobj(response, file)

        download("panda.xml")
        download("LICENSE")
        model = ElementTree.parse(folder / "panda.xml")
        meshes = sorted({f"assets/{mesh.attrib['file']}" for mesh in model.findall("./asset/mesh")})
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(download, meshes))
        folder.rename(target)
    print(f"Installed Panda model at {target}")


if __name__ == "__main__":
    main()
