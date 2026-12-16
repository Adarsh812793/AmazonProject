"""Shared pytest setup."""

import matplotlib

# Draw charts in memory: tests need no windows, so they should not depend on Tk.
matplotlib.use("Agg")
