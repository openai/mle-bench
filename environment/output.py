"""Read untrusted agent output archives without restoring container filesystem metadata."""

import io
import os
import shutil
import tarfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath


class _ArchiveStream(io.RawIOBase):
    """Adapt Docker's variable-sized chunks to a bounded, forward-only reader."""

    def __init__(self, chunks: Iterable[bytes]):
        self._chunks = (memoryview(chunk) for chunk in chunks if chunk)
        self._pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self._pending:
            self._pending = next(self._chunks, memoryview(b""))
        count = min(len(buffer), len(self._pending))
        buffer[:count] = self._pending[:count]
        self._pending = self._pending[count:]
        return count


def _copy_member(archive: tarfile.TarFile, member: tarfile.TarInfo, destination: Path) -> None:
    parts = PurePosixPath(member.name).parts
    if (
        not parts
        or parts[0] != destination.name
        or ".." in parts
        or "\\" in member.name
        or (os.name == "nt" and ":" in member.name)
        or "\x00" in member.name
    ):
        raise ValueError(f"Unexpected output path: {member.name!r}")

    # The runner chose and created the root. Only the path below it comes from the archive.
    target = destination.joinpath(*parts[1:])
    if member.isdir():
        target.mkdir(parents=True, exist_ok=True)
    elif (
        len(parts) > 1
        and member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
        and not member.issparse()
        and member.size >= 0
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(member) as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
    else:
        raise ValueError(f"Unsupported output entry: {member.name!r}")


def extract_output_archive(
    chunks: Iterable[bytes], container_file_path: str, local_dir: Path
) -> None:
    """Collect one output directory under the runner-owned run directory."""
    name = PurePosixPath(container_file_path).name
    if not name or name == ".." or "\\" in name or ":" in name or local_dir.is_symlink():
        raise ValueError("Invalid output destination")

    destination = local_dir / name
    # Claim the directory in one operation. Never merge with or clean up an existing output.
    destination.mkdir(mode=0o700)
    try:
        with _ArchiveStream(chunks) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                _copy_member(tar, member, destination)
            if not tar.members:
                raise ValueError(f"Missing output directory: {name!r}")
    except BaseException:
        shutil.rmtree(destination)
        raise
