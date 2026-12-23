from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from findpaper.opener import OpenPdfError, open_pdf


def test_open_pdf_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "gone.pdf"
    with pytest.raises(OpenPdfError, match="sync"):
        open_pdf(missing)


def test_open_pdf_missing_xdg_open_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr("findpaper.opener.shutil.which", lambda _cmd: None)

    with pytest.raises(OpenPdfError, match="xdg-open"):
        open_pdf(pdf)


def test_open_pdf_launches_detached_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr("findpaper.opener.shutil.which", lambda _cmd: "/usr/bin/xdg-open")

    calls: list[tuple[list[str], dict[str, object]]] = []

    def _fake_popen(cmd: list[str], **kwargs: object) -> object:
        calls.append((cmd, kwargs))
        return object()

    monkeypatch.setattr("findpaper.opener.subprocess.Popen", _fake_popen)
    open_pdf(pdf)

    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == ["/usr/bin/xdg-open", str(pdf)]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["start_new_session"] is True
    assert kwargs["close_fds"] is True


def test_open_pdf_wraps_os_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr("findpaper.opener.shutil.which", lambda _cmd: "/usr/bin/xdg-open")

    def _boom(_cmd: list[str], **_kwargs: object) -> object:
        raise OSError("spawn failed")

    monkeypatch.setattr("findpaper.opener.subprocess.Popen", _boom)
    with pytest.raises(OpenPdfError, match="spawn failed"):
        open_pdf(pdf)
