"""Allow the portable Windows runtime to load extension DLLs from long extraction paths."""
import os
import sys


def extended_path(path):
    if not os.path.isabs(path) or path.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    path = os.path.normpath(path)
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


sys.path[:] = [extended_path(path) for path in sys.path]
