from .dylib import address_of_symbol as address_of_symbol, add_symbol as add_symbol, load_library_permanently as load_library_permanently
from .executionengine import (
	create_mcjit_compiler as create_mcjit_compiler,
	check_jit_execution as check_jit_execution,
	ExecutionEngine as ExecutionEngine,
)
from .initfini import (
	initialize as initialize,
	initialize_all_targets as initialize_all_targets,
	initialize_all_asmprinters as initialize_all_asmprinters,
	initialize_native_target as initialize_native_target,
	initialize_native_asmprinter as initialize_native_asmprinter,
	initialize_native_asmparser as initialize_native_asmparser,
	shutdown as shutdown,
	llvm_version_info as llvm_version_info,
)
from .linker import link_modules as link_modules
from .module import parse_assembly as parse_assembly, parse_bitcode as parse_bitcode, ModuleRef as ModuleRef
from .options import set_option as set_option
from .newpassmanagers import (
	create_new_module_pass_manager as create_new_module_pass_manager,
	create_new_function_pass_manager as create_new_function_pass_manager,
	create_pass_builder as create_pass_builder,
	create_pipeline_tuning_options as create_pipeline_tuning_options,
	PruneStats as PruneStats,
	dump_refprune_stats as dump_refprune_stats,
	set_time_passes as set_time_passes,
	report_and_reset_timings as report_and_reset_timings,
	RefPruneSubpasses as RefPruneSubpasses,
	NewPassManager as NewPassManager,
	ModulePassManager as ModulePassManager,
	FunctionPassManager as FunctionPassManager,
	PipelineTuningOptions as PipelineTuningOptions,
	TimePassesHandler as TimePassesHandler,
	PassBuilder as PassBuilder,
)
from .targets import (
	Triple as Triple,
	get_process_triple as get_process_triple,
	get_triple_parts as get_triple_parts,
	FeatureMap as FeatureMap,
	get_host_cpu_features as get_host_cpu_features,
	get_default_triple as get_default_triple,
	get_host_cpu_name as get_host_cpu_name,
	llvm_version_major as llvm_version_major,
	get_object_format as get_object_format,
	create_target_data as create_target_data,
	TargetData as TargetData,
	RELOC as RELOC,
	CODEMODEL as CODEMODEL,
	Target as Target,
	TargetMachine as TargetMachine,
)
from .value import Linkage as Linkage, Visibility as Visibility, StorageClass as StorageClass, ValueKind as ValueKind, ValueRef as ValueRef
from .typeref import TypeKind as TypeKind, TypeRef as TypeRef
from .analysis import get_function_cfg as get_function_cfg, view_dot_graph as view_dot_graph
from .object_file import SectionIteratorRef as SectionIteratorRef, ObjectFileRef as ObjectFileRef
from .context import (
	create_context as create_context,
	get_global_context as get_global_context,
	ContextRef as ContextRef,
	GlobalContextRef as GlobalContextRef,
)
from .orcjit import (
	JITLibraryBuilder as JITLibraryBuilder,
	ResourceTracker as ResourceTracker,
	LLJIT as LLJIT,
	create_lljit_compiler as create_lljit_compiler,
)
from .config import (
	has_svml as has_svml,
	build_llvm_linkage_type as build_llvm_linkage_type,
	build_libstdcxx_linkage_type as build_libstdcxx_linkage_type,
	package_format as package_format,
	llvm_assertions_state as llvm_assertions_state,
	get_sysinfo as get_sysinfo,
)
