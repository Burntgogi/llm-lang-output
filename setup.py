"""Setuptools build script compiling the native C++17 shared library and bundling UCD/native assets."""
from __future__ import annotations
from pathlib import Path
import shutil
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class _BuildNativeSharedLib(build_ext):
    """Build native/lang_policy_capi.cpp as a plain C ABI shared library inside llm_lang_output/."""

    def get_export_symbols(self, ext: Extension) -> list[str]:
        return []

    def get_ext_filename(self, ext_name: str) -> str:
        ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
        parts = ext_name.split(".")
        parts[-1] = "lang_policy" + ext
        return str(Path(*parts))

    def build_extensions(self) -> None:
        is_msvc = self.compiler.compiler_type == "msvc"
        for ext in self.extensions:
            if is_msvc:
                ext.extra_compile_args = ["/std:c++17", "/O2", "/EHsc"]
                ext.define_macros = [("LP_BUILDING_DLL", "1")]
            else:
                ext.extra_compile_args = ["-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden"]
                ext.define_macros = [("LP_BUILDING_DLL", "1")]
        super().build_extensions()


class _BuildPyWithAssets(build_py):
    """Bundle UCD 17.0 tables and native C++ headers inside the built package for non-editable installs."""

    def run(self) -> None:
        super().run()
        pkg_root = Path(self.build_lib) / "llm_lang_output"
        ucd_dst = pkg_root / "_assets" / "ucd17"
        ucd_dst.mkdir(parents=True, exist_ok=True)
        for src in (ROOT / "assets" / "ucd17").glob("*.txt"):
            shutil.copy2(src, ucd_dst / src.name)
        nat_dst = pkg_root / "_native_src"
        nat_dst.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.hpp", "*.h", "*.cpp"):
            for src in (ROOT / "native").glob(pattern):
                shutil.copy2(src, nat_dst / src.name)


setup(
    ext_modules=[
        Extension(
            name="llm_lang_output._native_bin",
            sources=["native/lang_policy_capi.cpp"],
            include_dirs=["native"],
            language="c++",
        ),
    ],
    cmdclass={
        "build_ext": _BuildNativeSharedLib,
        "build_py": _BuildPyWithAssets,
    },
)
