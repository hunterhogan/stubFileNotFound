from llvmlite.binding import ffi as ffi
from _typeshed import Incomplete

def set_option(name: Incomplete, option: Incomplete) -> None:
	"""Set the given LLVM "command-line" option.

	For example set_option("test", "-debug-pass=Structure") would display
	all optimization passes when generating code.
	"""
