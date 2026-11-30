"""Download simulator assets without fetching model weights or training data."""

from pathlib import Path
import shutil
import sys
import zipfile


def unpack(archive, destination, assets_only=False):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            path = Path(member.filename)
            if assets_only:
                if "assets" not in path.parts:
                    continue
                path = Path(*path.parts[path.parts.index("assets") + 1:])
            target = (destination / path).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive path escapes asset directory: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def main():
    benchmark, source_arg = sys.argv[1:]
    source = Path(source_arg).resolve()
    if benchmark == "libero":
        if not (source / "libero/libero/assets").is_dir():
            raise FileNotFoundError("LIBERO source checkout is missing its bundled assets")
        return
    from huggingface_hub import hf_hub_download

    if benchmark == "libero-plus":
        assets = source / "libero/libero/assets"
        marker = assets / ".sag-assets-ready"
        if not marker.exists():
            archive = hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset")
            unpack(archive, assets, assets_only=True)
            if not assets.is_dir() or not any(assets.iterdir()):
                raise RuntimeError("LIBERO-Plus archive did not contain an assets directory")
            marker.touch()
    elif benchmark == "robotwin":
        assets = source / "assets"
        for folder in ("background_texture", "embodiments", "objects"):
            marker = assets / f".sag-{folder}-ready"
            if not marker.exists():
                archive = hf_hub_download("TianxingChen/RoboTwin2.0", f"{folder}.zip", repo_type="dataset")
                unpack(archive, assets)
                if not (assets / folder).is_dir():
                    raise FileNotFoundError(assets / folder)
                marker.touch()
    else:
        raise ValueError(benchmark)


if __name__ == "__main__":
    main()
