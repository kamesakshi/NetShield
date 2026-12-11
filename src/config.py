"""
config.py - one place for paths, column names and attack-category mapping.

Why a config file?
    Every other module imports from here, so file paths and column names are
    defined exactly ONCE. If a path changes, you change it here only.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths (all relative to the project root, so it works on Windows/Linux/Mac)
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
SAMPLE_DIR = ROOT_DIR / "sample_data"

TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"
MODEL_PATH = MODELS_DIR / "intrusion_model.pkl"
RESULTS_PATH = REPORTS_DIR / "evaluation_results.json"
REPORT_PNG = REPORTS_DIR / "evaluation_report.png"
# NETSHIELD_DB lets the tests use a temporary database instead of your real history
DB_PATH = Path(os.environ.get("NETSHIELD_DB", DATA_DIR / "netshield_history.db"))
SAMPLE_FILE = SAMPLE_DIR / "sample_traffic.csv"

RANDOM_STATE = 42  # fixed seed => same results every run

# ----------------------------------------------------------------------------
# NSL-KDD columns. The raw files have NO header row, so we name them ourselves.
# 41 input features + label (attack name) + difficulty (score added by NSL-KDD authors).
# ----------------------------------------------------------------------------
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

# Order matters: this is the column order inside the NSL-KDD files.
FEATURE_COLUMNS = (
    ["duration", "protocol_type", "service", "flag"] + NUMERIC_FEATURES[1:]
)
LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"
ALL_COLUMNS = FEATURE_COLUMNS + [LABEL_COLUMN, DIFFICULTY_COLUMN]

# Columns whose values are rates between 0 and 1 (used for validity checks).
RATE_COLUMNS = [c for c in NUMERIC_FEATURES if c.endswith("_rate")]

# ----------------------------------------------------------------------------
# Attack name -> category. KDDTest+ contains attack names that never appear in
# KDDTrain+ (e.g. mscan, apache2); they are mapped here too.
# ----------------------------------------------------------------------------
ATTACK_CATEGORY = {
    "normal": "Normal",
    # Denial of Service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probing / surveillance
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Remote to Local
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # User to Root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
CATEGORY_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]
ATTACK_CATEGORIES = ["DoS", "Probe", "R2L", "U2R"]

# ----------------------------------------------------------------------------
# Plain-English documentation of each feature (shown in the app + report).
# Group names follow the original KDD'99 description by Stolfo et al.
# ----------------------------------------------------------------------------
COLUMN_DOC = [
    # (name, group, description)
    ("duration", "Basic", "Length of the connection in seconds"),
    ("protocol_type", "Basic", "Transport protocol: tcp, udp or icmp"),
    ("service", "Basic", "Destination network service (http, ftp, smtp, ecr_i, ...)"),
    ("flag", "Basic", "Connection status flag (SF = normal, S0 = SYN sent, no reply, REJ = rejected, ...)"),
    ("src_bytes", "Basic", "Bytes sent from source to destination"),
    ("dst_bytes", "Basic", "Bytes sent from destination to source"),
    ("land", "Basic", "1 if source and destination host/port are the same, else 0"),
    ("wrong_fragment", "Basic", "Number of 'wrong' packet fragments"),
    ("urgent", "Basic", "Number of urgent packets"),
    ("hot", "Content", "Number of 'hot' indicators (access to system directories, program creation)"),
    ("num_failed_logins", "Content", "Number of failed login attempts"),
    ("logged_in", "Content", "1 if login succeeded, else 0"),
    ("num_compromised", "Content", "Number of 'compromised' conditions"),
    ("root_shell", "Content", "1 if a root shell was obtained"),
    ("su_attempted", "Content", "1 if an 'su root' command was attempted"),
    ("num_root", "Content", "Number of root accesses"),
    ("num_file_creations", "Content", "Number of file-creation operations"),
    ("num_shells", "Content", "Number of shell prompts"),
    ("num_access_files", "Content", "Number of operations on access-control files"),
    ("num_outbound_cmds", "Content", "Number of outbound commands in an ftp session (constant 0 in NSL-KDD)"),
    ("is_host_login", "Content", "1 if the login belongs to the 'host' list"),
    ("is_guest_login", "Content", "1 if the login is a 'guest' login"),
    ("count", "Time-based (2 s window)", "Connections to the same destination host in the past 2 seconds"),
    ("srv_count", "Time-based (2 s window)", "Connections to the same service in the past 2 seconds"),
    ("serror_rate", "Time-based (2 s window)", "Share of those connections with SYN errors"),
    ("srv_serror_rate", "Time-based (2 s window)", "Share of same-service connections with SYN errors"),
    ("rerror_rate", "Time-based (2 s window)", "Share of connections with REJ errors"),
    ("srv_rerror_rate", "Time-based (2 s window)", "Share of same-service connections with REJ errors"),
    ("same_srv_rate", "Time-based (2 s window)", "Share of connections to the same service"),
    ("diff_srv_rate", "Time-based (2 s window)", "Share of connections to different services"),
    ("srv_diff_host_rate", "Time-based (2 s window)", "Share of same-service connections to different hosts"),
    ("dst_host_count", "Host-based (last 100 conns)", "Connections to the same destination host (of last 100)"),
    ("dst_host_srv_count", "Host-based (last 100 conns)", "Connections to the same host AND service (of last 100)"),
    ("dst_host_same_srv_rate", "Host-based (last 100 conns)", "Share of connections to the same service"),
    ("dst_host_diff_srv_rate", "Host-based (last 100 conns)", "Share of connections to different services"),
    ("dst_host_same_src_port_rate", "Host-based (last 100 conns)", "Share of connections from the same source port"),
    ("dst_host_srv_diff_host_rate", "Host-based (last 100 conns)", "Share of same-service connections to different hosts"),
    ("dst_host_serror_rate", "Host-based (last 100 conns)", "Share of connections with SYN errors"),
    ("dst_host_srv_serror_rate", "Host-based (last 100 conns)", "Share of same-service connections with SYN errors"),
    ("dst_host_rerror_rate", "Host-based (last 100 conns)", "Share of connections with REJ errors"),
    ("dst_host_srv_rerror_rate", "Host-based (last 100 conns)", "Share of same-service connections with REJ errors"),
    ("label", "Target", "Attack name or 'normal' (NOT used as an input feature)"),
    ("difficulty", "Target", "Difficulty score added by NSL-KDD authors (NOT used as an input feature)"),
]

# Sanity check so a typo in the lists above is caught immediately on import.
assert len(FEATURE_COLUMNS) == 41, "NSL-KDD must have exactly 41 input features"
assert set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) == set(FEATURE_COLUMNS)
