import platform
import importlib.util
import matplotlib as mpl
mpl.use('Agg')


collect_ignore = []

# Ignore sporco.cupy tests if cupy not available
if importlib.util.find_spec('cupy') is None:
    collect_ignore.append('cupy')

# Ignore sporco.mpiutil tests if mpi4py not available
if importlib.util.find_spec('mpi4py') is None:
    collect_ignore.append('test_mpiutil.py')

# Ignore tests of modules depending on multiprocessing fork ability
# on Windows and MacOS platform
if platform.system() == 'Windows' or platform.system() == 'Darwin':
    collect_ignore.extend(['admm/test_parcbpdn.py',
                           'dictlrn/test_prlcnscdl.py'])
