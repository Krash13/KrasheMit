from setuptools import setup, Extension, find_packages
import sys
import pybind11

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/std:c++17"]
else:
    extra_compile_args = ["-O3", "-std=c++17"]

ext_modules = [
    Extension(
        "krashemit.ico",
        sources=[
            "src/ico.cpp",
        ],
        include_dirs=[
            pybind11.get_include(),
        ],
        language="c++",
        extra_compile_args=extra_compile_args,
        optional=True,
    )
]

def readme():
  with open('README.md', 'r', encoding="utf-8") as f:
    return f.read()

setup(
  name='krashemit',
  version='1.2.0',
  author='Krash13',
  author_email='krasheninnikov.r.s@muctr.ru',
  description='Library for solving optimization problems using the interacting countries algorithm',
  long_description=readme(),
  long_description_content_type='text/markdown',
  url='https://github.com/Krash13/KrasheMit',
  packages=find_packages(),
  ext_modules=ext_modules,
  install_requires=['numpy>=1.22.1', 'scipy<=1.13.0',
                    'graycode>=1.0.5', 'matplotlib>=3.10.7',
                    'pyTelegramBotAPI>=4.29.1', 'pybind11'
                    ],
  classifiers=[
    'Programming Language :: Python :: 3.9',
    'License :: OSI Approved :: BSD License',
    'Operating System :: OS Independent'
  ],
  keywords='Optimization, evolutionary algorithms, nature-inspired algorithms',
  project_urls={},
  python_requires='>=3.9'
)
