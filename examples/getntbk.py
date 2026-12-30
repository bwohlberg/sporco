#!/usr/bin/env python

"""Get notebooks from sporco-notebooks on GitHub."""

import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sporco.util import netgetdata


if os.path.exists('notebooks'):
    print('Error: notebooks directory already exists')
else:
    url = 'https://codeload.github.com/bwohlberg/sporco-notebooks/zip/master'
    zipdat = netgetdata(url)
    zipobj = zipfile.ZipFile(zipdat)
    # Extracting a trusted zip archive from our own repository, so no
    # path-traversal validation of member names is performed
    zipobj.extractall()
    extracted_dir = 'sporco-notebooks-master'
    if not os.path.isdir(extracted_dir):
        sys.exit("Error: expected directory '%s' not found after "
                  "extracting zip archive; the default branch of "
                  "sporco-notebooks may have changed" % extracted_dir)
    os.symlink(extracted_dir, 'notebooks')
