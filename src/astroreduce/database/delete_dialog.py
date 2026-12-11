"""Database ▸ Inspect ▸ Delete: confirm removing frames from the database,
optionally also from the archive (moved to the Trash)."""

from __future__ import annotations

from ..widgets.delete_dialog import DeleteDialog


class DeleteFramesDialog(DeleteDialog):
    def __init__(self, filepaths: list, parent=None):
        n = len(filepaths)
        super().__init__(
            filepaths,
            question=f"Remove {n} frame{'s' if n != 1 else ''} from the database?",
            hint="They are not added again by Database ▸ Update.",
            title="Delete Frames",
            parent=parent,
        )
