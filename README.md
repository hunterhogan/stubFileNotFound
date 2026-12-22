<!-- path-sync copy -n hunterhogan -->
# stubFileNotFound: Stub Type Files that reduce complaints from Pylance and Ruff

- I usually run [stubdefaulter](https://github.com/JelleZijlstra/stubdefaulter).
- I sometimes add missing annotations.
- I sometimes use `Any` for missing annotations so type checkers don't complain about "UNKNOWN".
- Most changes are automated, but not sophisticated.

This is a useful tool for me, but I haven't really figured out how to make it useful for more people.

## stub files got found

1. I donated `resampy` to typeshed: [PyPI install](https://pypi.org/project/types-resampy/).
2. I'm contributing work on `cytoolz` and `toolz` to [`toolz-stubs`](https://github.com/mgrinshpon/toolz-stubs), which is incorporating [`cytoolz-stubs`](https://github.com/OutSquareCapital/cytoolz-stubs), too.

## How to Contribute

1. Create or improve a stub file.
2. Submit a Pull Request.

## Usage

The following might work for you, but I don't really know for sure.

To use the stub files from this repository:

1. Clone the repository.

   ```sh
   git clone https://github.com/hunterhogan/stubFileNotFound.git
   ```

2. Tell your type checker about the `stubs` directory.

### Visual Studio Code

Relevant settings may include

- `python.analysis.stubPath`
- `mypy-type-checker.args` "--custom-typeshed-dir=typings"

### Install only the stubs that your project needs

`installStubs.py` copies stubs from this repository into your project's `typings` folder.

1. List the stubs in your project's `pyproject.toml`. Each item is the path of a folder in `stubs`.

   ```toml
   [tool.stubFileNotFound]
   stubs = ["google/colab", "soundfile"]
   ```

2. In the folder that has that `pyproject.toml`, run the installer with [uv](https://docs.astral.sh/uv/).

   ```sh
   uv run https://raw.githubusercontent.com/hunterhogan/stubFileNotFound/main/stubFileNotFound/installStubs.py
   ```

If `../stubFileNotFound` is a checkout of this repository, the installer copies from it, including changes that are not committed. Otherwise, it clones this repository from GitHub into a temporary folder. With a checkout, you can also run its copy of the installer:

```sh
uv run ../stubFileNotFound/stubFileNotFound/installStubs.py
```

Run the installer again after the stubs or your list change. It also removes the stubs that you no longer list.

The stubs in `typings` are copies, so edit them in `stubs`, not in `typings`. If the installer could lose your work, such as an edit or a new file in a copy, it changes nothing and names the folder. It also leaves links alone. It records what it installed in `typings/stubFileNotFound.json`, and if `typings/.gitignore` is missing, it creates one so Git ignores the folder.

## Tools I might use to create a stub

1. Copy and paste the signature into a stub file. Improve it.
2. [mypy](https://www.mypy-lang.org/) [`stubgen`](https://mypy.readthedocs.io/en/stable/stubgen.html)

   ```sh
   stubgen --verbose --include-docstrings ^
   --include-private --output typings ^
   --package nameOfAnInstalledPackage
   ```

   VS Code: `workbench.action.openGlobalKeybindingsFile`

   ```json
    {
        "args": {
            "text": "stubgen --include-private --include-docstrings --output typings --verbose -p ${selectedText}\n"
        },
        "command": "workbench.action.terminal.sendSequence",
        "key": "ctrl+shift+t"
    },
   ```

   2026-10-16: "Hey, thanks, old me! I wanted the keybinding information, and here it is!"

3. [pyright](https://github.com/microsoft/pyright)
   1. `pyright --createstub nameOfAnInstalledPackage`
   2. ["Quick Fix"](https://microsoft.github.io/pyright/#/type-stubs?id=generating-type-stubs-in-vs-code) in VS Code.
4. [Pylance](https://marketplace.visualstudio.com/items?itemName=ms-python.python) if `reportMissingTypeStubs` is enabled and the stub is missing: ["Quick Fix"](https://microsoft.github.io/pyright/#/type-stubs?id=generating-type-stubs-in-vs-code)

## Check stubs against the installed package

Install the `stub-checks` extra for mypy's [stubtest](https://mypy.readthedocs.io/en/stable/stubtest.html). Install the runtime version the stubs target. For llvmlite 0.50, run these commands in PowerShell from the project root with the virtual environment activated.

```powershell
$env:MYPYPATH = 'stubs'
stubtest llvmlite --ignore-missing-stub
```

`--ignore-missing-stub` limits the comparison to declarations in the stubs and allows the public stubs to omit internal runtime objects.

## Tools that can allegedly create a stub

1. [MonkeyType](https://github.com/Instagram/MonkeyType)
2. [stubgen-pyx](https://github.com/jon-edward/stubgen-pyx): `stubgen-pyx /path/to/package`
3. [stub-generator](https://pypi.org/project/stub-generator/)

### Tools I probably won't use

1. [Nuitka-Stubgen](https://github.com/Nuitka/Nuitka-Stubgen): [`pip install AST-Stubgen`](https://pypi.org/project/AST-Stubgen/)

   ```python
   import pathlib
   import Ast_Stubgen
   pathlib.Path('typings/Ast_Stubgen').mkdir(parents=True, exist_ok=True)
   Ast_Stubgen.generate_stub('.venv/Lib/site-packages/Ast_Stubgen/stubgen.py', 'typings/Ast_Stubgen/stubgen.pyi')
   Ast_Stubgen.generate_stub('.venv/Lib/site-packages/Ast_Stubgen/__init__.py', 'typings/Ast_Stubgen/__init__.pyi')
   ```

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
