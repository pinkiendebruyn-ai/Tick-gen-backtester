from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

ext = Extension(
    "lob_engine",
    sources=["lob_engine.pyx"],
    include_dirs=[numpy.get_include()],
    extra_compile_args=["-O3", "-march=native", "-ffast-math"],
)

setup(
    name="lob_engine",
    ext_modules=cythonize(
        ext,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
)
