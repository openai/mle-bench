import io
import os
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from environment.output import extract_output_archive


def make_archive(*entries: tarfile.TarInfo | tuple[str, bytes]) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for entry in entries:
            if isinstance(entry, tarfile.TarInfo):
                archive.addfile(entry)
            else:
                name, contents = entry
                info = tarfile.TarInfo(name)
                info.size = len(contents)
                archive.addfile(info, io.BytesIO(contents))
    return data.getvalue()


class TestContainerOutput(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "run"
        self.run.mkdir()
        self.outside = self.run.parent / "outside"
        self.outside.write_bytes(b"unchanged")
        (self.run / "run.log").write_bytes(b"host log")

    def tearDown(self):
        self.assertEqual(self.outside.read_bytes(), b"unchanged")
        self.assertEqual((self.run / "run.log").read_bytes(), b"host log")

    def test_collects_nested_files_and_empty_directories_across_chunks(self):
        empty = tarfile.TarInfo("submission/empty/")
        empty.type = tarfile.DIRTYPE
        contents = bytes(range(256)) * 512
        data = make_archive(empty, ("submission/nested/file", contents))
        chunks = iter([data[:1], b"", data[1:513], data[513:]])
        extract_output_archive(chunks, "/home/submission", self.run)
        self.assertTrue((self.run / "submission/empty").is_dir())
        self.assertEqual((self.run / "submission/nested/file").read_bytes(), contents)
        self.assertCountEqual(self.run.iterdir(), [self.run / "submission", self.run / "run.log"])

    def test_does_not_restore_container_permissions(self):
        info = tarfile.TarInfo("code/main.py")
        info.mode = 0o7777
        extract_output_archive([make_archive(info)], "/home/code", self.run)
        output = self.run / "code/main.py"
        self.assertTrue(output.is_file())
        self.assertEqual(output.stat().st_mode & 0o7111, 0)

    @unittest.skipIf(os.name == "nt", "Windows filenames cannot contain colons")
    def test_timestamped_log(self):
        name = "logs/2026-12-22T12:00:00.log"
        extract_output_archive([make_archive((name, b"log"))], "/home/logs", self.run)
        self.assertEqual((self.run / name).read_bytes(), b"log")

    def test_rejects_unexpected_paths_and_removes_partial_output(self):
        for name in (
            "../outside",
            "submission/../../outside",
            str(self.outside),
            "submission/../run.log",
            "run.log",
            "logs/file",
            "submission-extra/file",
            "submission/..\\outside",
        ):
            with self.subTest(name=name):
                data = make_archive(("submission/first", b"ok"), (name, b"unexpected"))
                with self.assertRaises(ValueError):
                    extract_output_archive([data], "/home/submission", self.run)
                self.assertEqual(list(self.run.iterdir()), [self.run / "run.log"])

    def test_rejects_links_and_special_files(self):
        for kind in (
            tarfile.SYMTYPE,
            tarfile.LNKTYPE,
            tarfile.FIFOTYPE,
            tarfile.CHRTYPE,
            tarfile.BLKTYPE,
            b"?",
        ):
            with self.subTest(kind=kind):
                info = tarfile.TarInfo("submission/entry")
                info.type = kind
                info.linkname = "submission/first"
                data = make_archive(("submission/first", b"ok"), info)
                with self.assertRaises(ValueError):
                    extract_output_archive([data], "/home/submission", self.run)
                self.assertEqual(list(self.run.iterdir()), [self.run / "run.log"])

    def test_collects_three_outputs_separately_and_refuses_recollection(self):
        empty = tarfile.TarInfo("code/")
        empty.type = tarfile.DIRTYPE
        outputs = {
            "submission": ("submission/submission.csv", b"predictions"),
            "logs": ("logs/run.log", b"agent log"),
            "code": empty,
        }
        for name, entry in outputs.items():
            extract_output_archive([make_archive(entry)], f"/home/{name}", self.run)

        for name in outputs:
            with self.subTest(name=name), self.assertRaises(FileExistsError):
                data = make_archive((f"{name}/new", b"unexpected"))
                extract_output_archive([data], f"/home/{name}", self.run)

        self.assertEqual((self.run / "submission/submission.csv").read_bytes(), b"predictions")
        self.assertEqual((self.run / "logs/run.log").read_bytes(), b"agent log")
        self.assertEqual(list((self.run / "code").iterdir()), [])
        self.assertEqual({p.name for p in self.run.iterdir()}, {"run.log", *outputs})

    def test_failed_collection_preserves_earlier_outputs(self):
        path = "submission/submission.csv"
        extract_output_archive([make_archive((path, b"original"))], "/home/submission", self.run)
        data = make_archive(("logs/first", b"ok"), (path, b"unexpected"))
        with self.assertRaises(ValueError):
            extract_output_archive([data], "/home/logs", self.run)
        self.assertEqual((self.run / path).read_bytes(), b"original")
        self.assertFalse((self.run / "logs").exists())

    def test_output_must_be_a_directory(self):
        for data in (make_archive(), make_archive(("submission", b"file"))):
            with self.assertRaises(ValueError):
                extract_output_archive([data], "/home/submission", self.run)
            self.assertFalse((self.run / "submission").exists())

    def test_existing_file_is_untouched(self):
        destination = self.run / "submission"
        destination.write_bytes(b"original")
        data = make_archive(("submission/file", b""))
        with self.assertRaises(FileExistsError):
            extract_output_archive([data], "/home/submission", self.run)
        self.assertEqual(destination.read_bytes(), b"original")

    def test_existing_output_link_is_untouched(self):
        destination = self.run / "submission"
        destination.symlink_to(self.run.parent, target_is_directory=True)
        data = make_archive(("submission/outside", b"unexpected"))
        with self.assertRaises(FileExistsError):
            extract_output_archive([data], "/home/submission", self.run)
        self.assertTrue(destination.is_symlink())

    def test_duplicate_file_is_rejected(self):
        data = make_archive(("submission/file", b"one"), ("submission/file", b"two"))
        with self.assertRaises(FileExistsError):
            extract_output_archive([data], "/home/submission", self.run)
        self.assertEqual(list(self.run.iterdir()), [self.run / "run.log"])

    def test_incomplete_file_is_discarded(self):
        data = make_archive(("submission/file", b"contents"))
        with self.assertRaises(tarfile.ReadError):
            extract_output_archive([data[:513]], "/home/submission", self.run)
        self.assertEqual(list(self.run.iterdir()), [self.run / "run.log"])


class TestSaveOutput(unittest.TestCase):
    def test_both_runtimes_report_errors_and_preserve_existing_files(self):
        from agents.run import save_output

        submission = make_archive(("submission/submission.csv", b"original"))
        invalid_logs = make_archive(("run.log", b"unexpected"))
        for config in ({}, {"runtime": "sysbox-runc"}):
            with self.subTest(config=config), TemporaryDirectory() as tmp:
                run = Path(tmp)
                (run / "run.log").write_bytes(b"host log")
                (run / "tmp.tar").write_bytes(b"existing file")
                container = Mock()
                if config:
                    container.exec_run.side_effect = [
                        Mock(output=iter([submission])),
                        Mock(output=iter([invalid_logs])),
                    ]
                else:
                    container.get_archive.side_effect = [
                        (iter([submission]), {}),
                        (iter([invalid_logs]), {}),
                    ]

                with self.assertRaises(ValueError):
                    save_output(container, run, config)
                self.assertEqual((run / "run.log").read_bytes(), b"host log")
                self.assertEqual((run / "tmp.tar").read_bytes(), b"existing file")
                self.assertEqual((run / "submission/submission.csv").read_bytes(), b"original")
                self.assertFalse((run / "logs").exists())
                self.assertFalse((run / "code").exists())
