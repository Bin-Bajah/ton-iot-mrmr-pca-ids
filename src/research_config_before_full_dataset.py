from pathlib import Path

# Project paths
BASE_DIR = Path(r"C:\Users\DELL LATITUDE 7300\IIoT_IDS_Project")
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Verified ToN-IoT network dataset
DATASET_PATH = PROCESSED_DIR / "ton_iot_network_verified.csv"

# Output directories
RESEARCH_RESULTS_DIR = RESULTS_DIR / "research"
RESEARCH_MODELS_DIR = MODELS_DIR / "research"

# Reproducibility
SEED = 42
SEEDS = [1, 2, 3, 4, 5]

# Prediction targets
BINARY_TARGET = "label"
MULTICLASS_TARGET = "type"

CLASS_NAMES = [
    "normal",
    "ddos",
    "dos",
    "injection",
    "mitm",
    "password",
    "ransomware",
    "scanning",
    "xss",
    "backdoor",
]

# Dataset metadata: never use these as predictive features
METADATA_COLUMNS = ["source_file", "label", "type"]

# Identifiers and timestamp
IDENTIFIER_COLUMNS = [
    "uid", "src_ip", "src_port", "dst_ip", "dst_port"
]
TIME_COLUMN = "ts"

# Feature configurations
FEATURE_CONFIGURATIONS = {
    "S0": {"method": "none"},
    "S1_23": {"method": "mRMR", "n_features": 23},
    "S1_31": {"method": "mRMR", "n_features": 31},
    "S2": {"method": "PCA", "n_components": 18},
}

# Experimental settings
EXPERIMENT_SETTINGS = {
    "setting_1": {
        "description": "Reference-style preprocessing before split",
        "preprocessing_fit": "full_dataset",
        "keep_identifiers": True,
        "keep_timestamp": True,
        "split": "random_stratified",
        "train_fraction": 0.70,
        "leaky": True,
    },
    "setting_2": {
        "description": "Train-only preprocessing, identifiers retained",
        "preprocessing_fit": "training_only",
        "keep_identifiers": True,
        "keep_timestamp": True,
        "split": "random_stratified",
        "train_fraction": 0.70,
        "leaky": False,
    },
    "setting_3": {
        "description": "Train-only preprocessing, identifiers removed",
        "preprocessing_fit": "training_only",
        "keep_identifiers": False,
        "keep_timestamp": False,
        "split": "random_stratified",
        "train_fraction": 0.70,
        "leaky": False,
    },
    "setting_4": {
        "description": "Primary fair temporal evaluation",
        "preprocessing_fit": "training_only",
        "keep_identifiers": False,
        "keep_timestamp": False,
        "split": "per_class_temporal",
        "train_fraction": 0.70,
        "leaky": False,
    },
}

# Required classifiers
CLASSIFIER_CONFIG = {
    "GaussianNB": {},
    "KNN": {"n_neighbors": 5},
    "DecisionTree": {"criterion": "gini"},
    "LinearSVM": {},
    "AdaBoost": {"n_estimators": 50},
    "BaggingTrees": {"n_estimators": 50},
    "LSTM": {
        "hidden_units": 200,
        "epochs": 10,
        "learning_rate": 0.001,
    },
}

# No SMOTE in the main experiments
USE_SMOTE = False

# Computational-cost measurement
COST_CONFIG = {
    "cpu_threads": 1,
    "inference_records": 10000,
    "inference_repeats": 10,
}

# Statistical analysis
STATISTICAL_CONFIG = {
    "bootstrap_iterations": 1000,
    "significance_level": 0.05,
    "multiple_testing_correction": "Holm",
}

for directory in [
    MODELS_DIR,
    RESULTS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_MODELS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
