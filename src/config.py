"""Shared constants for the forecasting pipeline."""

HORIZON = 28  # forecast horizon in days; also the minimum lag of every demand feature
N_FOLDS = 7  # 7 x 28 days also covers the 6-month inventory simulation
SEED = 42  # LightGBM and double ML random state
