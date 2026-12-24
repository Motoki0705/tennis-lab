"""Light parts of the utilities must not load what only heavier parts need."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_configuration_import_does_not_load_opencv() -> None:
    subprocess.run([sys.executable, "-c", """
import sys
class RejectOpenCV:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cv2':
            raise ImportError('OpenCV deliberately unavailable')
sys.meta_path.insert(0, RejectOpenCV())
from src.utils.configuration import NonHydraPathBoundary
assert 'src.utils.rendering' not in sys.modules
"""], check=True, timeout=30)


def test_rendering_remains_available_on_explicit_access() -> None:
    subprocess.run([sys.executable, "-c", """
import src.utils
assert src.utils.rendering is src.utils.rendering
assert src.utils.rendering.__name__ == 'src.utils.rendering'
try:
    src.utils.nonexistent
except AttributeError:
    pass
else:
    raise AssertionError('unknown attributes must raise')
"""], check=True, timeout=30)


def test_saving_artifacts_needs_only_the_standard_library() -> None:
    """The Colab worker imports the store with the Python of the VM."""
    root = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, "-I", "-S", "-c", f"""
import sys
sys.path.insert(0, {str(root)!r})
from src.utils.artifact_store import GoogleDriveArtifactStore
assert 'src.utils.artifact_store.snapshots' not in sys.modules
"""], check=True, timeout=30)


def test_snapshot_store_remains_available_on_explicit_access() -> None:
    subprocess.run([sys.executable, "-c", """
from src.utils import artifact_store
from src.utils.artifact_store import RcloneSnapshotStore
assert artifact_store.RcloneSnapshotStore is RcloneSnapshotStore
assert not hasattr(artifact_store, 'nonexistent')
"""], check=True, timeout=30)
