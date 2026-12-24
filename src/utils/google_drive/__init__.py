"""Google Drive over its REST API, with nothing but the standard library.

Training, the tennis-drive skill and the worker on a Colab VM share this client. The
worker runs with the Python of the VM, which has none of the project's packages.
"""

from .client import FOLDER, DriveClient, DriveFile, Incomplete, SameName
from .connection import DriveError, DriveLogin, DriveUnavailable
from .local import LocalHashes, local_tree, refuse_other_kinds

__all__ = [
    "FOLDER",
    "DriveClient",
    "DriveError",
    "DriveFile",
    "DriveLogin",
    "DriveUnavailable",
    "Incomplete",
    "LocalHashes",
    "SameName",
    "local_tree",
    "refuse_other_kinds",
]
