"""Keeps the tests on few threads, because the machine is shared. ORBITVOX_TEST_THREADS changes it."""
import os

from p14_codecs import cap_threads

cap_threads(int(os.environ.get("ORBITVOX_TEST_THREADS", 2)))
