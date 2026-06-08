# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 20:12:51 2025

@author: Kerre
"""

import platform
print(platform.architecture())

import os
import sys
import ctypes

spec = None
try:
    import importlib.util as importlib_util
    spec = importlib_util.find_spec("torch")
except ImportError:
    print("No torch")
    pass

if spec and spec.origin:
    base_dir = os.path.dirname(spec.origin)
    dll_path = os.path.join(base_dir, 'lib', 'c10.dll')
    if os.path.exists(dll_path):
        ctypes.CDLL(dll_path)
        print("c10.dll loaded manually.")

from PyQt5.QtWidgets import QApplication
import torch
