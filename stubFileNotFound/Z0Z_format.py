# ruff: file-ignore[undocumented-public-module]
from __future__ import annotations

from hunterMakesPy.kitFilesystem import writePython
from stubFileNotFound.fileDiscovery import discoverStubFiles
from typing import TYPE_CHECKING
import subprocess  # ruff: ignore[suspicious-subprocess-import]

if TYPE_CHECKING:
	from pathlib import Path

# ruff: file-ignore[start-process-with-partial-path]
if __name__ == "__main__":
	listRelativePaths: list[str] = ['hyper_connections', 'PoPE_pytorch', 'rotary_embedding_torch']

	convertFilesTOutf8: bool = True
	stubdefaulter吗: bool = True
	pyupgrade吗: bool = True
	pyupgradeVersion: str = 'py311-plus'
	ruffFix吗: bool = True
	writePython吗: bool = True

	listPathFilenames: list[Path] = discoverStubFiles(listRelativePaths)

	for pathFilename in listPathFilenames:
		if convertFilesTOutf8:
			subprocess.run(['normalizer', '-n', '-m', '-r', '-f', str(pathFilename)], check=False)
		# stubdefaulter
		if pyupgrade吗:
			subprocess.run(['pyupgrade', f'--{pyupgradeVersion}', str(pathFilename)], check=False)
		if ruffFix吗:
			subprocess.run(['ruff', 'check', '--fix', str(pathFilename)], check=False)
		if writePython吗:
			writePython(pathFilename.read_text(encoding='utf-8'), pathFilename, keepImportsUnused=True)
