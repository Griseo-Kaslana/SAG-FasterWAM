"""Asset preparation handles upstream archive nesting and confines extraction."""

from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.setup.prepare_assets import unpack


class SetupAssetsTests(unittest.TestCase):
    def test_plus_nested_asset_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "assets.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("upstream/release/assets/textures/a.png", b"texture")
                package.writestr("upstream/release/notes.md", b"not an asset")
            unpack(archive, root / "assets", assets_only=True)
            self.assertEqual((root / "assets/textures/a.png").read_bytes(), b"texture")
            self.assertFalse((root / "assets/notes.md").exists())

    def test_rejects_archive_path_outside_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "assets.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("../outside", b"content")
            with self.assertRaisesRegex(ValueError, "escapes"):
                unpack(archive, root / "assets")
            self.assertFalse((root / "outside").exists())
