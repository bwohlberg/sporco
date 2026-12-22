"""SPORCO package configuration.

Project metadata, dependencies, and package discovery are declared in
pyproject.toml. This file exists only to install the example scripts
under a version-specific share/doc directory, which requires a dynamic
glob that cannot be expressed as static pyproject.toml configuration.
"""

import os
import os.path
from ast import literal_eval
from glob import glob
from setuptools import setup


name = 'sporco'

# Get version number from sporco/__init__.py
with open(os.path.join(name, '__init__.py')) as f:
    version = next(
        literal_eval(line.split('=', 1)[1])
        for line in f if line.startswith('__version__')
    )

docdirbase = 'share/doc/%s-%s' % (name, version)
data = [(os.path.join(docdirbase, 'examples/scripts'),
        ['examples/scripts/index.rst'])]
for d in glob('examples/scripts/*'):
    if os.path.isdir(d):
        data.append((os.path.join(docdirbase, d),
                    [os.path.join(d, 'index.rst')] +
                    glob(os.path.join(d, '*.py'))))


setup(data_files=data)
