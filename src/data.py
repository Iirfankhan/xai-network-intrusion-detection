"""Data loading and preprocessing for NSL-KDD."""
from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]


def load_raw(filename: str) -> pd.DataFrame:
    """Read one NSL-KDD file and add a binary target (0 = normal, 1 = attack)."""
    df = pd.read_csv(RAW_DIR / filename, names=COLUMNS)
    df["attack_binary"] = (df["label"] != "normal").astype(int)
    return df


def load_train_test():
    """Return official KDDTrain+ and KDDTest+ as raw DataFrames."""
    return load_raw("KDDTrain+.txt"), load_raw("KDDTest+.txt")


def encode_categoricals(train: pd.DataFrame, test: pd.DataFrame):
    """One-hot encode categoricals using train categories only (no leakage).
    Test categories unseen in train are dropped; missing ones are zero-filled."""
    X_train = pd.get_dummies(train[FEATURES], columns=CATEGORICAL)
    X_test = pd.get_dummies(test[FEATURES], columns=CATEGORICAL)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train.astype(float), X_test.astype(float)


if __name__ == "__main__":
    train, test = load_train_test()
    print("Train:", train.shape, "| Test:", test.shape)
    print("Train attack ratio:", train["attack_binary"].mean().round(3))
    print("Test attack ratio: ", test["attack_binary"].mean().round(3))
    print("Attack types only in test:",
          sorted(set(test["label"]) - set(train["label"])))
    Xtr, Xte = encode_categoricals(train, test)
    print("Encoded shapes:", Xtr.shape, Xte.shape)