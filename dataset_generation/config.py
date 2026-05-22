# Graph structure
K_CHAINS = 2                  # number of disjoint chains per graph
DECOYS_PER_CHAIN = 4          # decoy branches per chain node
DECOY_LENGTH = 3              # length of each decoy branch
VALUE_VOCAB = 10              # node value vocabulary size (0..9)
DEPTHS = [2, 4, 8, 16]       # chain depths to evaluate

# Training
TRAIN_DEPTHS = [2, 4, 8, 16]
MODEL_LAYERS = [1, 2, 3, 4, 5]
NUM_TRAIN = 300_000
NUM_TEST = 5_000

# Model architecture
D_MODEL = 128
NHEAD = 8
DROPOUT = 0.0

# Optimization
LR = 1e-3
BATCH_SIZE = 512
WEIGHT_DECAY = 0.1
LABEL_SMOOTHING = 0.0
AUX_WEIGHT_IC = 0.3
EPOCHS_MAX = 30
EARLY_STOP_PATIENCE = 10

# LLM evaluation
LLM_TEST_SIZES = {2: 100, 4: 100, 8: 50, 16: 50}
LLM_MODELS = {
    "Qwen2.5-3B": "Qwen/Qwen2.5-3B-Instruct",
    "Phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
}
