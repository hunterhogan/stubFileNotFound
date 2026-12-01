# /// script
# requires-python = ">=3.12"
# dependencies = ["dulwich>=1.2.21"]
# ///
# ruff: file-ignore[undocumented-public-module, undocumented-public-function]
from __future__ import annotations

from dulwich.config import ConfigDict
from dulwich.porcelain import clone, NoneStream
from functools import partial
from hashlib import sha256
from itertools import chain, filterfalse
from operator import methodcaller
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import sys
import tomllib

def makeLookupDigest(pathRoot: Path, pathStub: Path) -> dict[str, str]:
	boxOfPathFilename: list[Path] = list(filter(Path.is_file, pathStub.rglob('*')))
	return dict(zip(
		map(methodcaller('as_posix'), map(methodcaller('relative_to', pathRoot), boxOfPathFilename))
		, map(methodcaller('hexdigest'), map(sha256, map(Path.read_bytes, boxOfPathFilename)))
		, strict=True
	))

def isStubReplaceable吗(stub: str, pathTypings: Path, boxOfDigestRecoverable: set[tuple[str, str]]) -> bool:
	pathStub: Path = pathTypings / stub
	# A link anywhere from `typings` to the stub: removing or copying through it would change the link's target.
	if pathStub.resolve() != Path.cwd().resolve() / pathStub:
		return False
	return makeLookupDigest(pathTypings, pathStub).items() <= boxOfDigestRecoverable

def installStubs(pathStubs: Path, boxOfStubRequested: list[str]) -> int:
	pathTypings: Path = Path('typings')
	pathFilenameInstalled: Path = pathTypings / 'stubFileNotFound.json'
	lookupInstalled: dict[str, dict[str, str]] = {}
	if pathFilenameInstalled.exists():
		lookupInstalled = json.loads(pathFilenameInstalled.read_text(encoding='utf-8'))
	# `resolve` gives the capitalization on disk, even if a request on Windows has another.
	boxOfPathStub: list[Path] = list(map(partial(Path.resolve, strict=True), map(pathStubs.joinpath, boxOfStubRequested)))
	lookupSource: dict[str, dict[str, str]] = dict(zip(
		map(methodcaller('as_posix'), map(methodcaller('relative_to', pathStubs), boxOfPathStub))
		, map(partial(makeLookupDigest, pathStubs), boxOfPathStub)
		, strict=True
	))
	boxOfStub: list[str] = list(lookupInstalled.keys() | lookupSource.keys())

	boxOfDigestRecoverable: set[tuple[str, str]] = set(chain.from_iterable(
		map(dict.items, chain(lookupInstalled.values(), lookupSource.values()))
	))
	boxOfStubBlocked: list[str] = list(filterfalse(
		partial(isStubReplaceable吗, pathTypings=pathTypings, boxOfDigestRecoverable=boxOfDigestRecoverable)
		, boxOfStub
	))
	if boxOfStubBlocked:
		message: str = (
			f"I changed nothing, because I could lose work in `{pathTypings}`: {boxOfStubBlocked = }. "
			"Each one is a link, or has a file that matches neither the source nor what I installed. "
			"Save any edits in `stubFileNotFound/stubs`, remove the link or folder, and run me again."
		)
		print(message, file=sys.stderr)  # ruff: ignore[print]
		return 1

	pathTypings.mkdir(exist_ok=True)
	# Remove every folder before the first copy: one stub can be inside another, such as `google/colab` in `google`.
	while boxOfStub:
		pathStub: Path = pathTypings / boxOfStub.pop()
		if pathStub.exists():
			shutil.rmtree(pathStub)
	boxOfStubAbsent: list[str] = list(lookupSource)
	while boxOfStubAbsent:
		stub: str = boxOfStubAbsent.pop()
		shutil.copytree(pathStubs / stub, pathTypings / stub, dirs_exist_ok=True)

	if lookupSource:
		pathFilenameInstalled.write_text(json.dumps(lookupSource, indent='\t') + '\n', encoding='utf-8', newline='\n')
		# A clone, such as in a cloud session, does not have the `/typings` line in `.git/info/exclude`.
		if not (pathTypings / '.gitignore').exists():
			(pathTypings / '.gitignore').write_text('*\n', encoding='utf-8', newline='\n')
	else:
		pathFilenameInstalled.unlink(missing_ok=True)

	message = (
		f"I installed these stubs in `{pathTypings}`: {list(lookupSource)}. "
		f"I removed these stubs, which `pyproject.toml` no longer requests: {list(lookupInstalled.keys() - lookupSource.keys())}."
	)
	print(message)  # ruff: ignore[print]
	return 0

def doTheNeedful() -> int:
	boxOfStubRequested: list[str] = (tomllib.loads(Path('pyproject.toml').read_text(encoding='utf-8'))
		.get('tool', {}).get('stubFileNotFound', {}).get('stubs', []))

	pathStubs: Path = Path('..', 'stubFileNotFound', 'stubs')
	if pathStubs.is_dir():
		message: str = f"I am reading stubs from `{pathStubs.resolve()}`."
		print(message, flush=True)  # ruff: ignore[print]
		return installStubs(pathStubs.resolve(), boxOfStubRequested)

	urlRepository: str = 'https://github.com/hunterhogan/stubFileNotFound.git'
	message = f"I did not find `{pathStubs}`, so I am reading stubs from a new clone of `{urlRepository}`."
	print(message, flush=True)  # ruff: ignore[print]
	with TemporaryDirectory() as pathClone:
		# Without `config`, dulwich applies the user's Git settings, which can change this HTTPS URL to SSH.
		clone(urlRepository, pathClone, depth=1, errstream=NoneStream(), config=ConfigDict()).close()
		return installStubs(Path(pathClone, 'stubs').resolve(), boxOfStubRequested)

if __name__ == '__main__':
	sys.exit(doTheNeedful())
