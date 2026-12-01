"""
SignSpeakPH - Flask backend (BATCH version)

Fixes both the speed problem AND an accuracy problem caused by it:
the old per-frame streaming design required a full network round trip for
EACH of the 30 frames. At 300-500ms/frame, collecting a "30-frame" sequence
took 10-15+ seconds of real time - but the model was trained on 30 frames
captured in under a second (natural webcam speed). Stretching that same
30-frame sequence across 15 seconds gives the LSTM a completely different,
much slower motion pattern than what it learned, which degrades accuracy -
independent of whether MediaPipe/TFLite themselves are fast or accurate.

This version has the BROWSER capture all 30 frames locally first (fast,
no network involved, matching how gesture data was originally recorded),
then sends them together in ONE request. The server processes all 30 and
returns a single prediction. This is fully stateless per request - no
shared sequence_buffer between requests/visitors needed anymore, which
also directly fixes the multi-instance slowdown you saw (no more
contention over one global buffer).

Local run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

import base64
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import unicodedata
import uuid

# MediaPipe tries GPU/EGL acceleration by default and silently falls back
# to CPU when it fails - but it retries this failed attempt on EVERY frame,
# wasting time each call. Render's servers have no GPU, so disable this
# attempt entirely before mediapipe is imported (must be set before import).
os.environ["MEDIAPIPE_DISABLE_GPU"] = os.environ.get("MEDIAPIPE_DISABLE_GPU", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# Monitoring and error tracking imports
import sentry_sdk
from flask import Flask, jsonify, render_template, request, session  # noqa: E402

# Security hardening imports
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sentry_sdk.integrations.flask import FlaskIntegration

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "httpserver_requests_total",
    "Total HTTP Requests",
    ["method", "endpoint", "http_status"],
)
REQUEST_LATENCY = Histogram(
    "httpserver_request_duration_seconds",
    "HTTP Request Latency",
    ["method", "endpoint"],
)
PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence_scores", "Confidence scores of predictions", ["sign"]
)
FEEDBACK_SUBMISSIONS = Counter(
    "feedback_submissions_total", "Total feedback submissions", ["rating"]
)


# TensorFlow is optional on Linux deployments using TFLite Runtime.
try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None

try:
    import tflite_runtime.interpreter as tflite
except ModuleNotFoundError as exc:
    if tf is None:
        raise RuntimeError(
            "Neither tflite-runtime nor TensorFlow is installed."
        ) from exc
    tflite = tf.lite


from src.config.settings import (
    CONFIG_PATH,
    LABELS_PATH,
    MODEL_PATH,
    NUM_FEATURES,
    PROHIBITED_SIGNS,
    SEQUENCE_LENGTH,
    THRESHOLD,
)
from src.constants import SIGN_INFO
from src.utils.mediapipe_utils import create_models  # noqa: E402
from src.utils.mediapipe_utils import extract_keypoints, mediapipe_detection

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

interpreter = tflite.Interpreter(model_path=str(MODEL_PATH), num_threads=2)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open(LABELS_PATH, "r") as f:
    ACTIONS = json.load(f)

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

# User-selectable live-recognition exclusions. This never changes model files.
RECOGNITION_SETTINGS_PATH = os.path.join(BASE_DIR, "data", "recognition_settings.json")
_recognition_settings_lock = threading.Lock()


def _load_disabled_signs():
    try:
        with open(RECOGNITION_SETTINGS_PATH, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        disabled = saved.get("disabled_signs", [])
        if not isinstance(disabled, list):
            return set()
        return {sign for sign in disabled if sign in ACTIONS}
    except (OSError, json.JSONDecodeError, AttributeError):
        return set()


DISABLED_SIGNS = _load_disabled_signs()

# ============================================================
# MODEL REGISTRY AND ACTIVE MODEL SELECTION
# ============================================================
# Supports:
# - Current production model
# - Historical TFLite releases
# - Validated and rejected candidate models
# - Full retraining models
#
# Switching models only changes the model used for inference.
# It does NOT overwrite or retrain the production model.

MODEL_REGISTRY = {
    "production": {
        "name": "Production Model (Current)",
        "kind": "production",
        "status": "stable",
        "description": "Current production TFLite model.",
    },
    # Historical production releases
    "v1.0.0": {
        "name": "Historical Model v1.0.0",
        "kind": "tflite",
        "model_path": "data/models/production/action_v1.0.0.tflite",
        "labels_path": "data/models/production/labels_v1.0.0.json",
        "config_path": "data/models/production/config_v1.0.0.json",
        "status": "historical",
    },
    "v1.1.0": {
        "name": "Historical Model v1.1.0",
        "kind": "tflite",
        "model_path": "data/models/production/action_v1.1.0.tflite",
        "labels_path": "data/models/production/labels_v1.1.0.json",
        "config_path": "data/models/production/config_v1.1.0.json",
        "status": "historical",
    },
    "v1.2.0": {
        "name": "Historical Model v1.2.0",
        "kind": "tflite",
        "model_path": "data/models/production/action_v1.2.0.tflite",
        "labels_path": "data/models/production/labels_v1.2.0.json",
        "config_path": "data/models/production/config_v1.2.0.json",
        "status": "historical",
    },
    "v1.3.0": {
        "name": "Historical Model v1.3.0",
        "kind": "tflite",
        "model_path": "data/models/production/action_v1.3.0.tflite",
        "labels_path": "data/models/production/labels_v1.3.0.json",
        "config_path": "data/models/production/config_v1.3.0.json",
        "status": "historical",
    },
    # Hybrid 1: equal voting across the four historical releases only.
    "hybrid_1": {
        "name": "Hybrid 1 — Historical Ensemble (Experimental)",
        "kind": "hybrid_voting",
        "members": [
            {
                "id": "v1.0.0",
                "model_path": "data/models/production/action_v1.0.0.tflite",
                "labels_path": "data/models/production/labels_v1.0.0.json",
            },
            {
                "id": "v1.1.0",
                "model_path": "data/models/production/action_v1.1.0.tflite",
                "labels_path": "data/models/production/labels_v1.1.0.json",
            },
            {
                "id": "v1.2.0",
                "model_path": "data/models/production/action_v1.2.0.tflite",
                "labels_path": "data/models/production/labels_v1.2.0.json",
            },
            {
                "id": "v1.3.0",
                "model_path": "data/models/production/action_v1.3.0.tflite",
                "labels_path": "data/models/production/labels_v1.3.0.json",
            },
        ],
        "tie_breaker": "v1.3.0",
        "status": "experimental",
        "warning": (
            "Experimental four-model ensemble. Evaluated on MP_Data, which may "
            "overlap with historical training data. Test live before relying on it."
        ),
    },
    # Validated candidate
    "candidate_20261126_022649_b1f6402c": {
        "name": "Candidate — Nov 26 (Validated)",
        "kind": "tflite_manifest",
        "model_path": (
            "data/models/candidates/" "candidate_20261126_022649_b1f6402c/action.tflite"
        ),
        "manifest_path": (
            "data/models/candidates/" "candidate_20261126_022649_b1f6402c/manifest.json"
        ),
        "status": "validated",
    },
    # Rejected candidates — available for controlled testing
    "candidate_20261129_135000_6af0a1ab": {
        "name": "Candidate — Nov 29 (Rejected: hindi_gusto)",
        "kind": "tflite_manifest",
        "model_path": (
            "data/models/candidates/" "candidate_20261129_135000_6af0a1ab/action.tflite"
        ),
        "manifest_path": (
            "data/models/candidates/" "candidate_20261129_135000_6af0a1ab/manifest.json"
        ),
        "status": "rejected",
        "warning": "Failed validation for hindi_gusto.",
    },
    "candidate_20261129_141847_f33a0e70": {
        "name": "Candidate — Nov 29 (Rejected)",
        "kind": "tflite_manifest",
        "model_path": (
            "data/models/candidates/" "candidate_20261129_141847_f33a0e70/action.tflite"
        ),
        "manifest_path": (
            "data/models/candidates/" "candidate_20261129_141847_f33a0e70/manifest.json"
        ),
        "status": "rejected",
        "warning": "Failed validation for gusto and hindi_gusto.",
    },
    "candidate_20261129_142949_a33cefe1": {
        "name": "Candidate — Nov 29 (Rejected)",
        "kind": "tflite_manifest",
        "model_path": (
            "data/models/candidates/" "candidate_20261129_142949_a33cefe1/action.tflite"
        ),
        "manifest_path": (
            "data/models/candidates/" "candidate_20261129_142949_a33cefe1/manifest.json"
        ),
        "status": "rejected",
        "warning": "Failed validation for gusto and hindi_gusto.",
    },
    "candidate_20261129_144226_32150fc7": {
        "name": "Candidate — Nov 29 (Incomplete Coverage)",
        "kind": "tflite_manifest",
        "model_path": (
            "data/models/candidates/" "candidate_20261129_144226_32150fc7/action.tflite"
        ),
        "manifest_path": (
            "data/models/candidates/" "candidate_20261129_144226_32150fc7/manifest.json"
        ),
        "status": "incomplete",
        "warning": "gusto and hindi_gusto had no validation samples.",
    },
    # Full retraining model
    "full_retrain_20261130_115924": {
        "name": "Full Retrain — Nov 30 (Pending Evaluation)",
        "kind": "tflite_labels",
        "model_path": (
            "data/models/candidates/"
            "full_retrain_20261130_115924/action_v1.3.0_test.tflite"
        ),
        "labels_path": (
            "data/models/candidates/" "full_retrain_20261130_115924/labels.json"
        ),
        "status": "pending evaluation",
        "warning": "Requires further independent evaluation.",
    },
    # Experimental Keras candidate
    "candidate_20261201_123533": {
        "name": "Candidate — Dec 1 (Experimental)",
        "kind": "keras_config",
        "model_path": (
            "data/models/retraining/candidates/"
            "candidate_20261201_123533/best_candidate.keras"
        ),
        "labels_path": (
            "data/models/retraining/candidates/" "candidate_20261201_123533/labels.json"
        ),
        "config_path": (
            "data/models/retraining/candidates/" "candidate_20261201_123533/config.json"
        ),
        "status": "experimental",
        "warning": (
            "Its reported test result covers kamusta only, "
            "not all 22 signs. It has not passed independent "
            "unseen-signer evaluation."
        ),
    },
}


# ============================================================
# MODEL SYNCHRONIZATION AND CACHE
# ============================================================

_active_model_lock = threading.RLock()
_inference_lock = threading.Lock()

MODEL_RUNTIME_CACHE = {}

ACTIVE_MODEL = "production"


# ============================================================
# MODEL FILE HELPERS
# ============================================================


def _model_file_path(relative_path):
    """Convert a project-relative model path into an absolute path."""
    normalized = relative_path.replace("\\", "/")
    return os.path.join(BASE_DIR, *normalized.split("/"))


def _read_model_labels(labels_path):
    """Load class labels from a JSON file."""
    full_path = _model_file_path(labels_path)

    with open(full_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, list):
        labels = data
    elif isinstance(data, dict):
        labels = data.get("actions") or data.get("labels") or data.get("classes")
    else:
        labels = None

    if not isinstance(labels, list) or not labels:
        raise ValueError(f"Invalid or empty labels file: {full_path}")

    return [str(label) for label in labels]


def _read_candidate_manifest(manifest_path):
    """Read candidate manifest and extract its class labels."""
    full_path = _model_file_path(manifest_path)

    with open(full_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    labels = (
        manifest.get("labels") or manifest.get("actions") or manifest.get("classes")
    )

    if not isinstance(labels, list) or not labels:
        raise ValueError(f"Manifest does not contain valid labels: {full_path}")

    return [str(label) for label in labels]


def _read_model_threshold(config_path, default=0.70):
    """Read model-specific confidence threshold when available."""
    if not config_path:
        return default

    full_path = _model_file_path(config_path)

    if not os.path.isfile(full_path):
        return default

    with open(full_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    threshold = config.get(
        "threshold",
        config.get("confidence_threshold", default),
    )

    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = default

    if not 0.0 <= threshold <= 1.0:
        return default

    return threshold


# ============================================================
# MODEL RUNTIME LOADER
# ============================================================


def _load_model_runtime(model_id):
    """
    Load and cache a model runtime.

    Production continues using the existing production interpreter.
    Historical and candidate models get their own separate runtimes.
    """

    if model_id == "production":
        return {
            "kind": "production",
            "labels": list(ACTIONS),
            "threshold": THRESHOLD,
        }

    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model ID: {model_id}")

    with _active_model_lock:
        if model_id in MODEL_RUNTIME_CACHE:
            return MODEL_RUNTIME_CACHE[model_id]

        info = MODEL_REGISTRY[model_id]

        if info["kind"] == "hybrid_voting":
            members = []
            all_labels = []

            for member_info in info["members"]:
                member_model_path = _model_file_path(member_info["model_path"])
                if not os.path.isfile(member_model_path):
                    raise FileNotFoundError(
                        f"Hybrid member model not found: {member_model_path}"
                    )

                member_labels = _read_model_labels(member_info["labels_path"])
                member_interpreter = tflite.Interpreter(
                    model_path=member_model_path,
                    num_threads=2,
                )
                member_interpreter.allocate_tensors()
                member_inputs = member_interpreter.get_input_details()
                member_outputs = member_interpreter.get_output_details()

                if len(member_inputs) != 1 or len(member_outputs) != 1:
                    raise ValueError(
                        f"Hybrid member {member_info['id']} must have one input and one output."
                    )
                if tuple(member_inputs[0]["shape"]) != (1, 30, 258):
                    raise ValueError(
                        f"Hybrid member {member_info['id']} has an incompatible input shape."
                    )
                if int(member_outputs[0]["shape"][-1]) != len(member_labels):
                    raise ValueError(
                        f"Hybrid member {member_info['id']} output size does not match its labels."
                    )
                if member_inputs[0]["dtype"] != np.float32:
                    raise ValueError(
                        f"Hybrid member {member_info['id']} does not accept float32 input."
                    )

                members.append(
                    {
                        "id": member_info["id"],
                        "interpreter": member_interpreter,
                        "input_details": member_inputs,
                        "output_details": member_outputs,
                        "labels": member_labels,
                        "lock": threading.Lock(),
                    }
                )
                for label in member_labels:
                    if label not in all_labels:
                        all_labels.append(label)

            if len(members) != 4:
                raise ValueError(
                    "Hybrid 1 must contain exactly four historical models."
                )

            runtime = {
                "kind": "hybrid_voting",
                "members": members,
                "labels": all_labels,
                "threshold": 0.70,
                "tie_breaker": info.get("tie_breaker", "v1.3.0"),
            }
            MODEL_RUNTIME_CACHE[model_id] = runtime
            logger.info(
                "Hybrid 1 runtime loaded with %d historical models.", len(members)
            )
            return runtime

        model_path = _model_file_path(info["model_path"])

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load labels
        if info["kind"] == "tflite_manifest":
            labels = _read_candidate_manifest(info["manifest_path"])
        else:
            labels = _read_model_labels(info["labels_path"])

        threshold = _read_model_threshold(info.get("config_path"))

        # ----------------------------------------------------
        # TFLite models
        # ----------------------------------------------------

        if info["kind"] in (
            "tflite",
            "tflite_manifest",
            "tflite_labels",
        ):
            model_interpreter = tflite.Interpreter(
                model_path=model_path,
                num_threads=2,
            )

            model_interpreter.allocate_tensors()

            input_info = model_interpreter.get_input_details()
            output_info = model_interpreter.get_output_details()

            if len(input_info) != 1 or len(output_info) != 1:
                raise ValueError(f"{model_id} must have one input and one output.")

            input_shape = tuple(input_info[0]["shape"])
            output_shape = tuple(output_info[0]["shape"])

            if input_shape != (1, 30, 258):
                raise ValueError(
                    f"{model_id} input shape is {input_shape}; "
                    "expected (1, 30, 258)."
                )

            if output_shape[-1] != len(labels):
                raise ValueError(
                    f"{model_id} output has {output_shape[-1]} classes, "
                    f"but its labels file has {len(labels)} labels."
                )

            if input_info[0]["dtype"] != np.float32:
                raise ValueError(
                    f"{model_id} expects {input_info[0]['dtype']}; "
                    "the current inference pipeline supplies float32."
                )

            runtime = {
                "kind": "tflite",
                "interpreter": model_interpreter,
                "input_details": input_info,
                "output_details": output_info,
                "labels": labels,
                "threshold": threshold,
                "lock": threading.Lock(),
            }

        # ----------------------------------------------------
        # Keras models
        # ----------------------------------------------------

        elif info["kind"] == "keras_config":
            if tf is None:
                raise RuntimeError(
                    "Loading Keras models requires TensorFlow. "
                    "This deployment currently uses TFLite Runtime."
                )

            keras_model = tf.keras.models.load_model(
                model_path,
                compile=False,
            )
            input_shape = tuple(keras_model.input_shape)
            output_shape = tuple(keras_model.output_shape)

            if input_shape != (None, 30, 258):
                raise ValueError(
                    f"{model_id} input shape is {input_shape}; "
                    "expected (None, 30, 258)."
                )

            if output_shape[-1] != len(labels):
                raise ValueError(
                    f"{model_id} output has {output_shape[-1]} classes, "
                    f"but its labels file has {len(labels)} labels."
                )

            runtime = {
                "kind": "keras",
                "model": keras_model,
                "labels": labels,
                "threshold": threshold,
            }

        else:
            raise ValueError(f"Unsupported model type: {info['kind']}")

        MODEL_RUNTIME_CACHE[model_id] = runtime

        logger.info(
            "Model runtime loaded: %s (%s)",
            model_id,
            info["status"],
        )

        return runtime


# ============================================================
# ACTIVE MODEL PREFERENCE
# ============================================================


def _read_active_model_preference():
    """Read saved model selection, defaulting safely to production."""

    try:
        with open(
            RECOGNITION_SETTINGS_PATH,
            "r",
            encoding="utf-8",
        ) as handle:
            saved = json.load(handle)

        selected = saved.get("active_model", "production")

        # Backward compatibility with the old selector.
        if selected == "experimental":
            selected = "candidate_20261201_123533"

        if selected in MODEL_REGISTRY:
            return selected

    except (
        OSError,
        json.JSONDecodeError,
        AttributeError,
    ):
        pass

    return "production"


def _save_active_model_preference(selected):
    """Save the selected model without overwriting other settings."""

    if selected not in MODEL_REGISTRY:
        raise ValueError("Unsupported model selection.")

    os.makedirs(
        os.path.dirname(RECOGNITION_SETTINGS_PATH),
        exist_ok=True,
    )

    with _recognition_settings_lock:
        saved = {}

        try:
            with open(
                RECOGNITION_SETTINGS_PATH,
                "r",
                encoding="utf-8",
            ) as handle:
                existing = json.load(handle)

            if isinstance(existing, dict):
                saved = existing

        except (OSError, json.JSONDecodeError):
            pass

        saved["active_model"] = selected

        temporary_path = RECOGNITION_SETTINGS_PATH + ".tmp"

        with open(
            temporary_path,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(saved, handle, indent=2)

        os.replace(
            temporary_path,
            RECOGNITION_SETTINGS_PATH,
        )


# ============================================================
# INITIALIZE ACTIVE MODEL
# ============================================================


def _initialize_active_model():
    """
    Restore saved model selection.

    If the selected model is unavailable or invalid,
    automatically fall back to production.
    """

    selected = _read_active_model_preference()

    try:
        _load_model_runtime(selected)

        logger.info(
            "Active recognition model restored: %s",
            selected,
        )

        return selected

    except Exception:
        logger.exception(
            "Could not restore model %s. " "Falling back to production.",
            selected,
        )

        return "production"


ACTIVE_MODEL = _initialize_active_model()

# ============================================================
# END MODEL REGISTRY
# ============================================================

app = Flask(__name__)
# Admin sessions are signed with a per-installation secret. Set a persistent
# SIGNSPEAKPH_SESSION_SECRET in the environment if sessions must survive restarts.
app.secret_key = os.environ.get("SIGNSPEAKPH_SESSION_SECRET") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_HTTPS", "false").lower() == "true",
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # Bound JSON/image upload size

# Initialize CORS
CORS(app)

# Initialize rate limiter
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=["100 per hour"],
    storage_uri="memory://",
)

# Pose + Hands models reused across requests.
models = create_models()

# Initialize Sentry for error tracking
sentry_dsn = os.environ.get("SENTRY_DSN")
if sentry_dsn:
    sentry_sdk.init(
        dsn=sentry_dsn,
        integrations=[FlaskIntegration()],
        traces_sample_rate=float(os.environ.get("SENTRY_TRACES_SAMPLE_RATE", "0.1")),
        environment=os.environ.get("FLASK_ENV", "production"),
    )
    logger.info("Sentry initialized for error tracking")
else:
    logger.warning("SENTRY_DSN not set, Sentry error tracking disabled")


# Middleware to collect metrics
@app.before_request
def before_request():
    request.start_time = time.time()


@app.after_request
def after_request(response):
    if hasattr(request, "start_time"):
        request_latency = time.time() - request.start_time
        REQUEST_LATENCY.labels(
            method=request.method, endpoint=request.endpoint or request.path
        ).observe(request_latency)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.endpoint or request.path,
            http_status=response.status_code,
        ).inc()
    return response


def decode_base64_image(data_url):
    """Convert a data:image/jpeg;base64,... string from the
    browser into an OpenCV frame."""
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame


# Security headers
@app.after_request
def add_security_headers(response):
    response.headers[
        "Strict-Transport-Security"
    ] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
@limiter.exempt
def health():
    """Liveness probe for the Docker HEALTHCHECK. Exempt from rate limiting so
    frequent probes are never answered with 429."""
    return jsonify({"status": "ok"}), 200


@app.route("/config")
@limiter.exempt
def get_config():
    """Client settings. templates/index.html calls this on page load to set the
    confidence-threshold slider to the server's value. Exempt from rate
    limiting so loading the page does not use up the visitor's quota."""
    return jsonify({"threshold": THRESHOLD}), 200


@app.route("/signs")
@limiter.exempt
def get_signs():
    """Sign vocabulary for the 'Learn the Signs' guide in templates/index.html.
    Exempt from rate limiting because the guide loads it on demand."""
    return jsonify(SIGN_INFO), 200


@app.route("/recognition-settings", methods=["GET", "POST"])
@limiter.exempt
def recognition_settings():
    """Read or persist signs excluded from live prediction selection."""
    global DISABLED_SIGNS

    if request.method == "GET":
        with _recognition_settings_lock:
            disabled = sorted(DISABLED_SIGNS)
        return jsonify({"signs": ACTIONS, "disabled_signs": disabled}), 200

    payload = request.get_json(silent=True) or {}
    requested = payload.get("disabled_signs")
    if not isinstance(requested, list) or any(
        not isinstance(sign, str) or sign not in ACTIONS for sign in requested
    ):
        return (
            jsonify({"error": "disabled_signs must contain supported sign labels"}),
            400,
        )

    # An empty enabled-sign set is valid: live recognition will return
    # "No enabled signs" until the user enables at least one class again.
    updated = set(requested)

    try:
        os.makedirs(os.path.dirname(RECOGNITION_SETTINGS_PATH), exist_ok=True)

        with _recognition_settings_lock:
            saved = {}

            try:
                with open(RECOGNITION_SETTINGS_PATH, "r", encoding="utf-8") as handle:
                    existing = json.load(handle)

                if isinstance(existing, dict):
                    saved = existing

            except (OSError, json.JSONDecodeError):
                pass

            saved["disabled_signs"] = sorted(updated)

            temporary_path = RECOGNITION_SETTINGS_PATH + ".tmp"

            with open(temporary_path, "w", encoding="utf-8") as handle:
                json.dump(saved, handle, indent=2)

            os.replace(temporary_path, RECOGNITION_SETTINGS_PATH)
            DISABLED_SIGNS = updated

        return jsonify({"status": "success", "disabled_signs": sorted(updated)}), 200

    except OSError:
        logger.exception("Could not save recognition settings")
        return jsonify({"error": "Could not save recognition settings"}), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Receives all SEQUENCE_LENGTH frames at once (captured locally by the
    browser at native speed), processes them, returns a single prediction.
    Fully stateless - no buffer shared across requests or visitors.
    """
    payload = request.get_json()
    if not payload or "images" not in payload:
        return jsonify({"error": "no images provided"}), 400

    images = payload["images"]
    if len(images) != SEQUENCE_LENGTH:
        return (
            jsonify(
                {"error": f"expected {SEQUENCE_LENGTH} frames, " f"got {len(images)}"}
            ),
            400,
        )

    t0 = time.time()
    sequence = []
    for data_url in images:
        frame = decode_base64_image(data_url)
        if frame is None:
            return jsonify({"error": "could not decode an image"}), 400
        _, results = mediapipe_detection(frame, models)
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
    t1 = time.time()

    input_data = np.expand_dims(sequence, axis=0).astype(np.float32)

    # Snapshot the active model selection.
    with _active_model_lock:
        selected_model = ACTIVE_MODEL

    # Load the selected model runtime.
    runtime = _load_model_runtime(selected_model)

    # Run inference using the selected model.
    if runtime["kind"] == "production":
        with _inference_lock:
            interpreter.set_tensor(
                input_details[0]["index"],
                input_data,
            )
            interpreter.invoke()

            res = interpreter.get_tensor(output_details[0]["index"])[0]

    elif runtime["kind"] == "tflite":
        with runtime["lock"]:
            model_interpreter = runtime["interpreter"]

            model_interpreter.set_tensor(
                runtime["input_details"][0]["index"],
                input_data,
            )

            model_interpreter.invoke()

            res = model_interpreter.get_tensor(runtime["output_details"][0]["index"])[0]

    elif runtime["kind"] == "keras":
        res = runtime["model"](
            input_data,
            training=False,
        ).numpy()[0]

    elif runtime["kind"] == "hybrid_voting":
        vote_counts = {label: 0 for label in runtime["labels"]}
        member_predictions = {}

        for member in runtime["members"]:
            with member["lock"]:
                member_interpreter = member["interpreter"]
                member_interpreter.set_tensor(
                    member["input_details"][0]["index"],
                    input_data,
                )
                member_interpreter.invoke()
                member_scores = member_interpreter.get_tensor(
                    member["output_details"][0]["index"]
                )[0]

            member_scores = np.nan_to_num(
                np.asarray(member_scores, dtype=np.float32),
                nan=-np.inf,
                posinf=-np.inf,
                neginf=-np.inf,
            )
            if not np.isfinite(member_scores).any():
                continue

            member_index = int(np.argmax(member_scores))
            member_label = member["labels"][member_index]
            member_predictions[member["id"]] = member_label
            vote_counts[member_label] = vote_counts.get(member_label, 0) + 1

        if not member_predictions:
            return (
                jsonify(
                    {
                        "text": "",
                        "confidence": 0.0,
                        "message": "Hybrid 1 could not produce a valid prediction.",
                        "model_id": selected_model,
                    }
                ),
                200,
            )

        highest_vote_count = max(vote_counts.values())
        tied_labels = [
            label for label, count in vote_counts.items() if count == highest_vote_count
        ]

        if len(tied_labels) > 1:
            # Match the Hybrid 1 evaluation rule: v1.3.0 breaks voting ties.
            winning_label = member_predictions.get(runtime["tie_breaker"])
            if winning_label is None:
                winning_label = tied_labels[0]
        else:
            winning_label = tied_labels[0]

        # The common post-processing below expects a score vector aligned to labels.
        # A vote share of 0.70 requires at least 3 of the 4 models to agree.
        res = np.zeros(len(runtime["labels"]), dtype=np.float32)
        winning_index = runtime["labels"].index(winning_label)
        res[winning_index] = vote_counts[winning_label] / len(runtime["members"])

    else:
        return jsonify({"error": "Unsupported model runtime."}), 500

    t2 = time.time()

    # Use the selected model's own labels and threshold.
    selected_actions = runtime["labels"]
    selected_threshold = runtime["threshold"]

    # Exclude disabled signs before selecting the highest score.
    with _recognition_settings_lock:
        disabled_signs = DISABLED_SIGNS.copy()

    selectable_scores = np.asarray(
        res,
        dtype=np.float32,
    ).copy()

    for class_index, sign in enumerate(selected_actions):
        if sign in disabled_signs:
            selectable_scores[class_index] = -np.inf

    if not np.isfinite(selectable_scores).any():
        return (
            jsonify(
                {
                    "text": "",
                    "confidence": 0.0,
                    "message": "No enabled signs",
                    "model_id": selected_model,
                }
            ),
            200,
        )

    idx = int(np.argmax(selectable_scores))
    confidence = float(res[idx])

    # Identify the predicted sign using this model's labels.
    predicted_sign = selected_actions[idx]

    # Preserve existing special-sign handling.
    if predicted_sign == "walang_anuman":
        return jsonify(
            {
                "text": "",
                "confidence": confidence,
                "model_id": selected_model,
            }
        )

    if predicted_sign in PROHIBITED_SIGNS:
        return jsonify(
            {
                "text": "",
                "confidence": confidence,
                "prohibited": True,
                "message": "This sign is not allowed",
                "model_id": selected_model,
            }
        )

    print(
        f"[timing] model={selected_model} "
        f"mediapipe_total={(t1-t0)*1000:.0f}ms "
        f"({(t1-t0)*1000/SEQUENCE_LENGTH:.0f}ms/frame) "
        f"inference={(t2-t1)*1000:.0f}ms"
    )

    if confidence > selected_threshold:
        return jsonify(
            {
                "text": predicted_sign,
                "confidence": confidence,
                "model_id": selected_model,
            }
        )

    return jsonify(
        {
            "text": "",
            "confidence": confidence,
            "model_id": selected_model,
        }
    )


@app.route("/corrections", methods=["POST"])
@limiter.limit("10 per hour")
def submit_correction():
    """Store a user's correction for maintainer review; never update the live model."""
    try:
        payload = request.get_json(silent=True) or {}
        predicted_label = str(payload.get("predicted_label", "")).strip()
        corrected_label = str(payload.get("corrected_label", "")).strip()
        notes = str(payload.get("notes", "")).strip()
        include_sequence = payload.get("include_sequence") is True

        if predicted_label not in ACTIONS:
            return jsonify({"error": "invalid predicted label"}), 400
        if corrected_label not in ACTIONS:
            return jsonify({"error": "please choose a supported corrected sign"}), 400
        if predicted_label == corrected_label:
            return (
                jsonify(
                    {
                        "error": "the corrected sign must be different from the prediction"
                    }
                ),
                400,
            )
        if len(notes) > 500:
            return jsonify({"error": "notes must be 500 characters or fewer"}), 400

        correction = {
            "id": str(uuid.uuid4()),
            "predicted_label": predicted_label,
            "corrected_label": corrected_label,
            "notes": notes,
            "sequence_included": include_sequence,
            "status": "pending",
            "timestamp": time.time(),
            "datetime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }

        if include_sequence:
            images = payload.get("images")
            if not isinstance(images, list) or len(images) != SEQUENCE_LENGTH:
                return (
                    jsonify(
                        {
                            "error": f"sequence consent requires exactly {SEQUENCE_LENGTH} frames"
                        }
                    ),
                    400,
                )

            sequence = []
            for data_url in images:
                if not isinstance(data_url, str) or len(data_url) > 500000:
                    return jsonify({"error": "invalid or oversized image frame"}), 400
                try:
                    frame = decode_base64_image(data_url)
                except (ValueError, TypeError):
                    frame = None
                if frame is None:
                    return jsonify({"error": "could not decode an image frame"}), 400
                _, results = mediapipe_detection(frame, models)
                keypoints = extract_keypoints(results)
                sequence.append(np.asarray(keypoints, dtype=np.float32).tolist())

            correction["sequence"] = sequence

        pending_dir = os.path.join(BASE_DIR, "data", "corrections", "pending")
        os.makedirs(pending_dir, exist_ok=True)
        correction_path = os.path.join(pending_dir, f"{correction['id']}.json")
        with open(correction_path, "w", encoding="utf-8") as file:
            json.dump(correction, file, indent=2)

        return (
            jsonify(
                {
                    "status": "success",
                    "message": "Correction submitted for review",
                    "id": correction["id"],
                    "sequence_included": include_sequence,
                }
            ),
            201,
        )

    except Exception:
        logger.exception("Correction submission failed")
        return jsonify({"error": "could not submit correction"}), 500


@app.route("/teach-sign", methods=["POST"])
@limiter.limit("5 per hour")
def submit_teaching_contribution():
    """Store a proposed new sign and consented landmark samples for review."""
    try:
        payload = request.get_json(silent=True) or {}
        display_name = str(payload.get("display_name", "")).strip()
        meaning = str(payload.get("meaning", "")).strip()
        notes = str(payload.get("notes", "")).strip()
        samples = payload.get("samples")

        if not display_name or len(display_name) > 60:
            return (
                jsonify({"error": "sign name is required (maximum 60 characters)"}),
                400,
            )
        if not meaning or len(meaning) > 120:
            return (
                jsonify(
                    {"error": "Filipino meaning is required (maximum 120 characters)"}
                ),
                400,
            )
        if len(notes) > 500:
            return jsonify({"error": "notes must be 500 characters or fewer"}), 400
        if not isinstance(samples, list) or not 3 <= len(samples) <= 5:
            return (
                jsonify({"error": "please record between 3 and 5 separate samples"}),
                400,
            )

        normalized = unicodedata.normalize("NFKD", display_name)
        normalized = normalized.encode("ascii", "ignore").decode("ascii").lower()
        label = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
        if not label or len(label) > 40:
            return (
                jsonify(
                    {
                        "error": "use a sign name that can be represented as a short label"
                    }
                ),
                400,
            )
        if label in ACTIONS:
            return (
                jsonify(
                    {
                        "error": "this sign is already supported; use Correct a Translation instead"
                    }
                ),
                409,
            )

        for folder_name in ("pending", "approved"):
            folder_path = os.path.join(BASE_DIR, "data", "teaching", folder_name)
            if not os.path.isdir(folder_path):
                continue
            for filename in os.listdir(folder_path):
                if not filename.endswith(".json"):
                    continue
                existing_path = os.path.join(folder_path, filename)
                try:
                    with open(existing_path, "r", encoding="utf-8") as existing_file:
                        existing = json.load(existing_file)
                except (OSError, json.JSONDecodeError):
                    continue
                if existing.get("label") == label:
                    return (
                        jsonify(
                            {
                                "error": "a contribution for this sign is already under review"
                            }
                        ),
                        409,
                    )

        processed_samples = []
        for sample_index, images in enumerate(samples, start=1):
            if not isinstance(images, list) or len(images) != SEQUENCE_LENGTH:
                return (
                    jsonify(
                        {
                            "error": (
                                f"sample {sample_index} must contain exactly "
                                f"{SEQUENCE_LENGTH} frames"
                            )
                        }
                    ),
                    400,
                )

            sequence = []
            for data_url in images:
                if not isinstance(data_url, str) or len(data_url) > 500000:
                    return jsonify({"error": "invalid or oversized image frame"}), 400
                try:
                    frame = decode_base64_image(data_url)
                except (ValueError, TypeError):
                    frame = None
                if frame is None:
                    return jsonify({"error": "could not decode an image frame"}), 400
                _, results = mediapipe_detection(frame, models)
                keypoints = np.asarray(extract_keypoints(results), dtype=np.float32)
                if (
                    keypoints.shape != (NUM_FEATURES,)
                    or not np.isfinite(keypoints).all()
                ):
                    return (
                        jsonify(
                            {
                                "error": "a captured frame did not produce valid landmarks"
                            }
                        ),
                        422,
                    )
                sequence.append(keypoints.tolist())

            processed_samples.append(sequence)

        contribution = {
            "id": str(uuid.uuid4()),
            "label": label,
            "display_name": display_name,
            "meaning": meaning,
            "notes": notes,
            "sample_count": len(processed_samples),
            "sequence_length": SEQUENCE_LENGTH,
            "num_features": NUM_FEATURES,
            "samples": processed_samples,
            "raw_video_saved": False,
            "consent_to_store_landmarks": True,
            "status": "pending",
            "timestamp": time.time(),
            "datetime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }

        pending_dir = os.path.join(BASE_DIR, "data", "teaching", "pending")
        os.makedirs(pending_dir, exist_ok=True)
        contribution_path = os.path.join(pending_dir, f"{contribution['id']}.json")
        with open(contribution_path, "w", encoding="utf-8") as file:
            json.dump(contribution, file, indent=2)

        return (
            jsonify(
                {
                    "status": "success",
                    "message": "New sign samples submitted for review",
                    "id": contribution["id"],
                    "label": label,
                    "sample_count": len(processed_samples),
                }
            ),
            201,
        )

    except Exception:
        logger.exception("New sign teaching submission failed")
        return jsonify({"error": "could not submit new sign samples"}), 500


@app.route("/feedback", methods=["POST"])
def handle_feedback():
    """Handle customer satisfaction feedback"""
    try:
        feedback_data = request.get_json()
        if not feedback_data:
            return jsonify({"error": "no feedback data provided"}), 400

        # Validate rating is between 1-5
        rating = feedback_data.get("rating")
        if rating is not None:
            try:
                rating = int(rating)
                if rating < 1 or rating > 5:
                    return (
                        jsonify({"error": "rating must be between 1 and 5"}),
                        400,
                    )
                feedback_data["rating"] = rating
            except (ValueError, TypeError):
                return (
                    jsonify({"error": "rating must be a number between 1 and 5"}),
                    400,
                )

        # Add timestamp
        feedback_data["timestamp"] = time.time()
        feedback_data["datetime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

        # Store feedback (simple JSON file approach)
        feedback_file = os.path.join(BASE_DIR, "data", "feedback", "feedback.json")

        os.makedirs(os.path.dirname(feedback_file), exist_ok=True)

        # Read existing feedback or create empty list
        if os.path.exists(feedback_file):
            with open(feedback_file, "r") as f:
                feedbacks = json.load(f)
        else:
            feedbacks = []

        # Add new feedback; its ID is its position in the list, which is what
        # PUT/DELETE /feedback/<id> use. The UI needs it to edit/delete.
        feedbacks.append(feedback_data)
        feedback_id = len(feedbacks) - 1

        # Write back to file
        with open(feedback_file, "w") as f:
            json.dump(feedbacks, f, indent=2)

        return (
            jsonify(
                {
                    "status": "success",
                    "message": "Feedback received",
                    "id": feedback_id,
                }
            ),
            200,
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feedback/<int:feedback_id>", methods=["PUT"])
def update_feedback(feedback_id):
    """Update existing feedback"""
    try:
        feedback_data = request.get_json()
        if not feedback_data:
            return jsonify({"error": "no feedback data provided"}), 400

        # Validate rating is between 1-5 if provided
        if "rating" in feedback_data:
            try:
                rating = int(feedback_data["rating"])
                if rating < 1 or rating > 5:
                    return (
                        jsonify({"error": "rating must be between 1 and 5"}),
                        400,
                    )
                feedback_data["rating"] = rating
            except (ValueError, TypeError):
                return (
                    jsonify({"error": "rating must be a number between 1 and 5"}),
                    400,
                )

        # Update timestamp
        feedback_data["timestamp"] = time.time()
        feedback_data["datetime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

        # Store feedback (simple JSON file approach)
        feedback_file = os.path.join(BASE_DIR, "data", "feedback", "feedback.json")

        # Read existing feedback
        if not os.path.exists(feedback_file):
            return jsonify({"error": "feedback not found"}), 404

        with open(feedback_file, "r") as f:
            feedbacks = json.load(f)

        # Check if feedback_id exists
        if feedback_id < 0 or feedback_id >= len(feedbacks):
            return jsonify({"error": "feedback not found"}), 404

        # Update the feedback
        feedbacks[feedback_id] = feedback_data

        # Write back to file
        with open(feedback_file, "w") as f:
            json.dump(feedbacks, f, indent=2)

        return (
            jsonify({"status": "success", "message": "Feedback updated"}),
            200,
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feedback/<int:feedback_id>", methods=["DELETE"])
def delete_feedback(feedback_id):
    """Delete existing feedback"""
    try:
        # Store feedback (simple JSON file approach)
        feedback_file = os.path.join(BASE_DIR, "data", "feedback", "feedback.json")

        # Read existing feedback
        if not os.path.exists(feedback_file):
            return jsonify({"error": "feedback not found"}), 404

        with open(feedback_file, "r") as f:
            feedbacks = json.load(f)

        # Check if feedback_id exists
        if feedback_id < 0 or feedback_id >= len(feedbacks):
            return jsonify({"error": "feedback not found"}), 404

        # Remove the feedback
        deleted_feedback = feedbacks.pop(feedback_id)

        # Write back to file
        with open(feedback_file, "w") as f:
            json.dump(feedbacks, f, indent=2)

        return (
            jsonify(
                {
                    "status": "success",
                    "message": "Feedback deleted",
                    "deleted": deleted_feedback,
                }
            ),
            200,
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- Local administrator review dashboard ---
def _admin_password_configured():
    return bool(os.environ.get("SIGNSPEAKPH_ADMIN_PASSWORD"))


def _admin_authenticated():
    return session.get("signspeakph_admin") is True


def _admin_csrf_valid():
    supplied = request.headers.get("X-CSRF-Token", "")
    expected = session.get("admin_csrf", "")
    return bool(supplied and expected and secrets.compare_digest(supplied, expected))


@app.route("/admin")
def admin_dashboard():
    return render_template("admin.html")


@app.route("/admin/login", methods=["POST"])
@limiter.limit("5 per hour")
def admin_login():
    if not _admin_password_configured():
        return (
            jsonify(
                {
                    "error": (
                        "Administrator password is not configured. "
                        "Set SIGNSPEAKPH_ADMIN_PASSWORD before starting SignSpeakPH."
                    )
                }
            ),
            503,
        )
    payload = request.get_json(silent=True) or {}
    supplied = str(payload.get("password", ""))
    expected = os.environ.get("SIGNSPEAKPH_ADMIN_PASSWORD", "")
    if not secrets.compare_digest(supplied, expected):
        return jsonify({"error": "Incorrect administrator password."}), 401
    session.clear()
    session["signspeakph_admin"] = True
    session["admin_csrf"] = secrets.token_urlsafe(32)
    return jsonify({"status": "success", "csrf_token": session["admin_csrf"]}), 200


@app.route("/admin/session")
def admin_session():
    if not _admin_authenticated():
        return (
            jsonify(
                {
                    "authenticated": False,
                    "password_configured": _admin_password_configured(),
                }
            ),
            200,
        )
    return (
        jsonify({"authenticated": True, "csrf_token": session.get("admin_csrf", "")}),
        200,
    )


@app.route("/admin/logout", methods=["POST"])
def admin_logout():
    if not _admin_authenticated() or not _admin_csrf_valid():
        return jsonify({"error": "Unauthorized request."}), 401
    session.clear()
    return jsonify({"status": "success"}), 200


@app.route("/admin/model-selection", methods=["GET", "POST"])
@app.route("/admin/model-selection", methods=["GET", "POST"])
def admin_model_selection():
    """Read or change the active live-recognition model."""

    global ACTIVE_MODEL

    # Require administrator authentication.
    if not _admin_authenticated():
        return jsonify({"error": "Administrator login required."}), 401

    # --------------------------------------------------------
    # GET: Return all registered models and their availability.
    # --------------------------------------------------------

    if request.method == "GET":
        with _active_model_lock:
            selected = ACTIVE_MODEL

        available_models = []

        for model_id, info in MODEL_REGISTRY.items():
            available = True

            if model_id != "production":
                if info["kind"] == "hybrid_voting":
                    available = all(
                        os.path.isfile(_model_file_path(member["model_path"]))
                        and os.path.isfile(_model_file_path(member["labels_path"]))
                        for member in info["members"]
                    )
                else:
                    model_path = _model_file_path(info["model_path"])
                    available = os.path.isfile(model_path)

                if info["kind"] == "tflite_manifest":
                    manifest_path = _model_file_path(info["manifest_path"])
                    available = available and os.path.isfile(manifest_path)

                elif info["kind"] in (
                    "tflite",
                    "tflite_labels",
                    "keras_config",
                ):
                    labels_path = _model_file_path(info["labels_path"])
                    available = available and os.path.isfile(labels_path)

            available_models.append(
                {
                    "id": model_id,
                    "name": info["name"],
                    "status": info.get("status", "unknown"),
                    "description": info.get("description", ""),
                    "warning": info.get("warning", ""),
                    "available": available,
                }
            )

        return (
            jsonify(
                {
                    "active_model": selected,
                    "models": available_models,
                }
            ),
            200,
        )

    # --------------------------------------------------------
    # POST: Change the active model.
    # --------------------------------------------------------

    if not _admin_csrf_valid():
        return jsonify({"error": "Invalid or missing security token."}), 403

    payload = request.get_json(silent=True) or {}
    requested = payload.get("model")

    if not isinstance(requested, str) or requested not in MODEL_REGISTRY:
        return jsonify({"error": "Invalid model selection."}), 400

    # Validate and load the requested model before switching.
    try:
        _load_model_runtime(requested)

    except Exception:
        logger.exception(
            "Model could not be loaded: %s",
            requested,
        )

        return (
            jsonify(
                {
                    "error": (
                        "The selected model could not be loaded. "
                        "The currently active model remains unchanged."
                    )
                }
            ),
            500,
        )

    # Save the preference before changing the active model.
    try:
        _save_active_model_preference(requested)

    except (OSError, ValueError):
        logger.exception("Could not save active model preference.")

        return jsonify({"error": "Could not save model selection."}), 500

    # Apply the new model.
    with _active_model_lock:
        ACTIVE_MODEL = requested

    logger.info(
        "Administrator selected live model: %s",
        requested,
    )

    selected_info = MODEL_REGISTRY[requested]

    return (
        jsonify(
            {
                "status": "success",
                "active_model": requested,
                "message": (f"{selected_info['name']} is now active."),
                "warning": selected_info.get("warning", ""),
            }
        ),
        200,
    )


@app.route("/admin/submissions", methods=["GET", "POST"])
def admin_submissions():
    if not _admin_authenticated():
        return jsonify({"error": "Administrator login required."}), 401
    if request.method == "GET":
        items = []
        roots = {
            "correction": os.path.join(BASE_DIR, "data", "corrections", "pending"),
            "teaching": os.path.join(BASE_DIR, "data", "teaching", "pending"),
        }
        for kind, folder in roots.items():
            if not os.path.isdir(folder):
                continue
            for filename in sorted(os.listdir(folder)):
                if not filename.endswith(".json"):
                    continue
                path = os.path.join(folder, filename)
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        item = json.load(handle)
                    summary = {
                        "id": str(item.get("id", filename[:-5])),
                        "type": kind,
                        "datetime": item.get("datetime", ""),
                        "notes": item.get("notes", ""),
                    }
                    if kind == "correction":
                        summary.update(
                            {
                                "predicted_label": item.get("predicted_label", ""),
                                "corrected_label": item.get("corrected_label", ""),
                                "sequence_included": item.get("sequence_included")
                                is True,
                            }
                        )
                    else:
                        summary.update(
                            {
                                "display_name": item.get("display_name", ""),
                                "label": item.get("label", ""),
                                "meaning": item.get("meaning", ""),
                                "sample_count": item.get("sample_count", 0),
                            }
                        )
                    items.append(summary)
                except (OSError, json.JSONDecodeError):
                    logger.warning(
                        "Could not read pending %s submission: %s", kind, filename
                    )
        items.sort(key=lambda value: value.get("datetime", ""), reverse=True)
        return jsonify({"submissions": items}), 200

    if not _admin_csrf_valid():
        return jsonify({"error": "Invalid or missing security token."}), 403
    payload = request.get_json(silent=True) or {}
    kind = str(payload.get("type", ""))
    action = str(payload.get("action", ""))
    identifier = str(payload.get("id", ""))
    try:
        identifier = str(uuid.UUID(identifier))
    except (ValueError, AttributeError):
        return jsonify({"error": "Invalid submission ID."}), 400
    if kind not in ("correction", "teaching") or action not in ("approve", "reject"):
        return jsonify({"error": "Invalid review action."}), 400

    pending_dir = os.path.join(
        BASE_DIR,
        "data",
        "corrections" if kind == "correction" else "teaching",
        "pending",
    )
    source = os.path.join(pending_dir, identifier + ".json")
    if not os.path.isfile(source):
        return (
            jsonify(
                {"error": "This pending submission no longer exists. Refresh the list."}
            ),
            404,
        )

    if kind == "correction":
        script = os.path.join(BASE_DIR, "scripts", "manage_corrections.py")
        command = [sys.executable, script, action, identifier]
        result = subprocess.run(
            command, cwd=BASE_DIR, capture_output=True, text=True, timeout=1800
        )
        if result.returncode != 0:
            logger.error("Correction review failed: %s", result.stderr or result.stdout)
            return (
                jsonify(
                    {"error": "Correction review failed. Check the application log."}
                ),
                500,
            )
        return (
            jsonify({"status": "success", "message": (result.stdout or "").strip()}),
            200,
        )

    destination_folder = os.path.join(
        BASE_DIR, "data", "teaching", "approved" if action == "approve" else "rejected"
    )
    os.makedirs(destination_folder, exist_ok=True)
    try:
        with open(source, "r", encoding="utf-8") as handle:
            contribution = json.load(handle)
        contribution["status"] = "approved" if action == "approve" else "rejected"
        contribution["reviewed_at"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime()
        )
        destination = os.path.join(destination_folder, identifier + ".json")
        with open(destination, "w", encoding="utf-8") as handle:
            json.dump(contribution, handle, indent=2)
        os.remove(source)
    except (OSError, json.JSONDecodeError):
        logger.exception("Teaching contribution review failed")
        return jsonify({"error": "Could not update this teaching submission."}), 500
    return (
        jsonify(
            {
                "status": "success",
                "message": (
                    f"New sign {action}{'d' if action.endswith('e') else 'ed'}. "
                    "It remains outside the live model until separately trained and evaluated."
                ),
            }
        ),
        200,
    )


# --- Read-only staged candidate comparison ---
def _validated_candidate_entries():
    candidates_root = os.path.join(BASE_DIR, "data", "models", "candidates")
    entries = []
    if not os.path.isdir(candidates_root):
        return entries

    for candidate_id in sorted(os.listdir(candidates_root), reverse=True):
        if not re.fullmatch(r"candidate_[A-Za-z0-9_-]{1,100}", candidate_id):
            continue
        candidate_dir = os.path.join(candidates_root, candidate_id)
        manifest_path = os.path.join(candidate_dir, "manifest.json")
        model_path = os.path.join(candidate_dir, "action.tflite")
        if not os.path.isfile(manifest_path) or not os.path.isfile(model_path):
            continue
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            logger.warning("Skipping unreadable candidate manifest: %s", candidate_id)
            continue

        if (
            manifest.get("candidate_id") != candidate_id
            or manifest.get("status") != "validated"
            or manifest.get("production_modified") is not False
        ):
            continue

        entries.append(
            {
                "candidate_id": candidate_id,
                "model_path": model_path,
                "created_utc": manifest.get("created_utc", ""),
                "baseline_accuracy": manifest.get(
                    "baseline_production_tflite_accuracy"
                ),
                "candidate_accuracy": manifest.get("candidate_tflite_accuracy"),
                "validation_samples": manifest.get("validation_samples"),
            }
        )
    return entries


@app.route("/admin/candidates", methods=["GET"])
def admin_candidates():
    if not _admin_authenticated():
        return jsonify({"error": "Administrator login required."}), 401

    candidates = _validated_candidate_entries()
    return (
        jsonify(
            {
                "candidates": [
                    {key: value for key, value in item.items() if key != "model_path"}
                    for item in candidates
                ]
            }
        ),
        200,
    )


@app.route("/admin/candidates/compare", methods=["POST"])
@limiter.limit("20 per hour")
def compare_candidate_live():
    if not _admin_authenticated():
        return jsonify({"error": "Administrator login required."}), 401
    if not _admin_csrf_valid():
        return jsonify({"error": "Invalid or missing security token."}), 403

    payload = request.get_json(silent=True) or {}
    candidate_id = str(payload.get("candidate_id", ""))
    images = payload.get("images")

    if not isinstance(images, list) or len(images) != SEQUENCE_LENGTH:
        return (
            jsonify(
                {"error": f"Exactly {SEQUENCE_LENGTH} camera frames are required."}
            ),
            400,
        )

    candidate = next(
        (
            item
            for item in _validated_candidate_entries()
            if item["candidate_id"] == candidate_id
        ),
        None,
    )
    if candidate is None:
        return (
            jsonify(
                {"error": "The selected validated candidate is no longer available."}
            ),
            404,
        )

    try:
        sequence = []
        for frame_index, data_url in enumerate(images, start=1):
            if not isinstance(data_url, str) or len(data_url) > 500000:
                return (
                    jsonify({"error": f"Frame {frame_index} is invalid or too large."}),
                    400,
                )
            try:
                frame = decode_base64_image(data_url)
            except (ValueError, TypeError):
                frame = None
            if frame is None:
                return (
                    jsonify({"error": f"Could not decode camera frame {frame_index}."}),
                    400,
                )

            _, results = mediapipe_detection(frame, models)
            keypoints = np.asarray(extract_keypoints(results), dtype=np.float32)
            if keypoints.shape != (NUM_FEATURES,) or not np.isfinite(keypoints).all():
                return (
                    jsonify(
                        {"error": f"Frame {frame_index} produced invalid landmarks."}
                    ),
                    422,
                )
            sequence.append(keypoints)

        input_data = np.asarray(sequence, dtype=np.float32)[np.newaxis, ...]

        # Use fresh interpreters so the comparison cannot change the live
        # prediction interpreter's state or replace either model.
        production_test_interpreter = tflite.Interpreter(
            model_path=str(MODEL_PATH), num_threads=2
        )
        candidate_test_interpreter = tflite.Interpreter(
            model_path=candidate["model_path"], num_threads=2
        )

        def run_test_interpreter(test_interpreter):
            test_interpreter.allocate_tensors()
            input_detail = test_interpreter.get_input_details()[0]
            output_detail = test_interpreter.get_output_details()[0]
            if input_detail["dtype"] != np.float32:
                raise TypeError("Model input is not float32.")
            if tuple(input_detail["shape"]) != (1, SEQUENCE_LENGTH, NUM_FEATURES):
                raise ValueError(
                    "Model input dimensions do not match this application."
                )
            if int(output_detail["shape"][-1]) != len(ACTIONS):
                raise ValueError(
                    "Model output classes do not match the active sign labels."
                )
            test_interpreter.set_tensor(input_detail["index"], input_data)
            test_interpreter.invoke()
            return test_interpreter.get_tensor(output_detail["index"])[0]

        production_scores = run_test_interpreter(production_test_interpreter)
        candidate_scores = run_test_interpreter(candidate_test_interpreter)
        production_index = int(np.argmax(production_scores))
        candidate_index = int(np.argmax(candidate_scores))

        return (
            jsonify(
                {
                    "candidate_id": candidate_id,
                    "production": {
                        "label": ACTIONS[production_index],
                        "confidence": float(production_scores[production_index]),
                    },
                    "candidate": {
                        "label": ACTIONS[candidate_index],
                        "confidence": float(candidate_scores[candidate_index]),
                    },
                    "same_prediction": production_index == candidate_index,
                    "note": (
                        "Agreement means both models chose the same label; "
                        "it does not establish that the sign was correctly performed."
                    ),
                }
            ),
            200,
        )
    except Exception:
        logger.exception("Live candidate comparison failed")
        return (
            jsonify(
                {"error": "Could not compare the models. Check the application log."}
            ),
            500,
        )


@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
