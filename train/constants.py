# We use 65 time bins per sequence to make 64 predictions.
BIN_MS = 20
CHUNK_LEN = 65
SEQ_LEN = CHUNK_LEN - 1
MIN_LEN = 17  # Drop the last segment of a trial if it has fewer than 17 bins.

# We only allow sequences to overlap during training.
TRAIN_STRIDE = 13
EVAL_STRIDE = 65

# These keep us from dividing by zero or taking the log of zero.
RATE_FLOOR = 1e-4
EPS = 1e-8
SD_FLOOR = 1e-3
RAW_PROB_FLOOR = 1e-30
RAW_RATE_FLOOR = 1e-12
PHATE_LOG_EPS = 1e-7

# We use every fifth bin to initialize the HMM with k-means.
HMM_TOL = 1e-3
HMM_KMEANS_SUBSAMPLE = 5
HMM_INIT_RATE_FLOOR = 0.01

# We need at least eight bins of history to compare against the recent average.
T0 = 8
WINDOW = 8
EVAL_BATCH = 256

# We vary the number of clusters and the number of nearest neighbors.
KS = (2, 4, 8, 16, 32)
KNN = (5, 20, 50)
KMEANS_N_INIT = 3

# We choose the ridge penalty for each linear probe on the validation set.
PROBE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100)
PCA_COMPONENTS = 16

# Spectral clustering
SPECTRAL_KS = (4, 8, 16)
SPECTRAL_KNN = 15

# Here we only compare histories where the HMM assigns the highest
# probability to the same state.
WITHIN_MIN_POINTS = 50
WITHIN_MIN_GROUPS = 5
WITHIN_PAIRS = 2000
WITHIN_MIN_DIST_SD = 1e-3  # Skip groups where the distances barely vary.

# We fix the seeds so we compare models on the same histories and pairs.
POINT_SEEDS = dict(te=0, va=1, tr=2)
ANALYSIS_SEED = 0
UNTRAINED_SEED_BASE = 900  # The untrained transformers use seeds 900, 901, etc.
WINDOW_SEEDS = dict(val=11, test=12)
PCA_WINDOW_SEED = 10

SETTINGS = ('real', 'synthetic')