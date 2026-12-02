"""Bounded SDK file reads, with explicit atomic-snapshot unlink semantics."""

import os
import stat


def _content_metadata(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_mode,
        info.st_uid,
        info.st_gid,
    )


def read_bounded_regular(path, limit, *, allow_atomic_unlink=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
            raise ValueError("bounded original regular file required")
        raw = os.read(fd, limit + 1)
        after = os.fstat(fd)
        if len(raw) != before.st_size or _content_metadata(before) != _content_metadata(after):
            raise ValueError("original observation changed during read")
        if allow_atomic_unlink is not True:
            # An unlink can become visible before the inode's ctime changes.
            if before.st_nlink == 0 or (before.st_nlink, before.st_ctime_ns) != (
                after.st_nlink,
                after.st_ctime_ns,
            ):
                raise ValueError("original observation changed during read")
            return raw

        # A write in the same filesystem tick can leave both timestamps
        # unchanged. Check the bytes on the same open descriptor, which still
        # refers to the old snapshot if the pathname was atomically replaced.
        repeated = os.pread(fd, len(raw) + 1, 0)
        final = os.fstat(fd)
        link_counts = (before.st_nlink, after.st_nlink, final.st_nlink)
        ctimes = (before.st_ctime_ns, after.st_ctime_ns, final.st_ctime_ns)
        metadata_changed = len(set(link_counts)) != 1 or len(set(ctimes)) != 1
        rename_possible = 0 <= final.st_nlink <= after.st_nlink <= before.st_nlink <= 1
        if (
            repeated != raw
            or _content_metadata(after) != _content_metadata(final)
            or (metadata_changed and not rename_possible)
            or (final.st_ctime_ns != after.st_ctime_ns and final.st_nlink != 0)
        ):
            raise ValueError("original observation changed during read")
        return raw
    finally:
        os.close(fd)
