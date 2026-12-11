"""Runs the pipeline (pipeline.sh on a work directory) as a
separate process. Its output goes line by line to the console; '##PROGRESS' lines
from astroreduce.pipeline are turned into progress updates instead.

The script runs in its own process group, so pause() / resume() can stop and
continue everything it started at once (bash, python, the worker pool, tee)
with SIGSTOP / SIGCONT, without touching astroreduce itself."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from astroreduce.pipeline import PROGRESS_MARK


class PipelineProcess(QObject):
    output = Signal(str)  # one line of the script's stdout/stderr
    progressed = Signal(int, int, str)
    finished = Signal(int)  # exit code (0 = success)
    pausedChanged = Signal(bool)

    def __init__(self, pipeline_dir: Path, command: list, parent=None):
        """`command`: the program and its arguments (astroreduce.pipeline.command())."""
        super().__init__(parent)
        self.pipeline_dir = Path(pipeline_dir)
        self.command = [str(part) for part in command]
        self._buffer = ""
        self._process = QProcess(self)
        self.paused = False
        # a new process group (setpgrp), then become the command
        self._process.setProgram(sys.executable)
        self._process.setArguments(
            ["-c", "import os, sys; os.setpgrp(); os.execvp(sys.argv[1], sys.argv[1:])", *self.command]
        )
        self._process.setWorkingDirectory(str(self.pipeline_dir))
        self._process.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("TQDM_DISABLE", "1")  # progress bars only make sense in a terminal
        env.insert("PYTHONUNBUFFERED", "1")
        self._process.setProcessEnvironment(env)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)

    def start(self):
        self._process.start()

    def is_running(self) -> bool:
        return self._process.state() != QProcess.NotRunning

    def _signal_group(self, sig) -> bool:
        pid = self._process.processId()
        if not pid or not self.is_running():
            return False
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def pause(self):
        if not self.paused and self._signal_group(signal.SIGSTOP):
            self.paused = True
            self.pausedChanged.emit(True)

    def resume(self):
        if self.paused and self._signal_group(signal.SIGCONT):
            self.paused = False
            self.pausedChanged.emit(False)

    def kill(self):
        """Stop the script and everything it started."""
        if not self._signal_group(signal.SIGKILL):
            self._process.kill()

    def wait(self, msecs: int = -1) -> bool:
        return self._process.waitForFinished(msecs)

    def _read(self):
        self._buffer += bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._emit_line(line)

    def _emit_line(self, line: str):
        line = line.rstrip("\r").split("\r")[-1]
        if line.startswith(PROGRESS_MARK):
            parts = line.split(maxsplit=3)
            try:
                self.progressed.emit(int(parts[1]), int(parts[2]), parts[3] if len(parts) > 3 else "")
                return
            except (IndexError, ValueError):
                pass
        if line.strip():
            self.output.emit(line)

    def _on_finished(self, exit_code: int, _status=None):
        self.paused = False
        self._read()
        if self._buffer:
            self._emit_line(self._buffer)
            self._buffer = ""
        self.finished.emit(exit_code)

    def _on_error(self, error):
        if error == QProcess.FailedToStart:
            self.output.emit(f"could not start {' '.join(self.command)}")
            self.finished.emit(-1)
