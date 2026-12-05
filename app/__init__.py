"""cal search-health-weights — candidate weight search for the member-space health score.

The package is deliberately small and has one job: search the grid of integer weight
vectors that a reviewer can reproduce by hand, rank them on a time- and company-split
validation slice, and write the outcome as a *calibration run record* that a human has
to review. Nothing here writes to the production weight table.
"""

__version__ = "1.0.0"
HEALTH_SCORE_MODULE_VERSION = "1.3.2"
