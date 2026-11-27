"""FROZEN Task 2 configuration.

Frozen before any VLM run on test images. Any later change must be logged in DEVIATIONS.md
(date, what, why). vlm_common.check_frozen() verifies the prompt hashes at every run.
"""

# ---- model ----
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
DTYPE = "bfloat16"

# ---- prompts (verbatim from the task text) ----
SINGLE_PROMPT = ("Based only on this mammogram, classify the overall breast tissue density. "
                 "Return exactly one label: LOWER_DENSITY, HIGHER_DENSITY, or UNSURE.")
PAIR_PROMPT = "Which mammogram shows greater overall breast tissue density? Return A, B, or UNSURE."
SINGLE_PROMPT_SHA256 = "ee49641fa92b94ca2a0c7119bc7f2990afb814e7678ee493abb2c110733248ed"
PAIR_PROMPT_SHA256 = "8a9c275f8334a99b5466d54dce85d7a0627190d0b107f1d712b1105f65b40ba1"

# Message layouts (user turn only, no system prompt, no filenames/labels/metadata)
#   single: [image, SINGLE_PROMPT]
#   pair  : ["Mammogram A:", image_A, "Mammogram B:", image_B, PAIR_PROMPT]
PAIR_LABEL_A = "Mammogram A:"
PAIR_LABEL_B = "Mammogram B:"

# ---- images ----
IMAGE_SIZE = 512                 # data/cache_512 PNGs (grayscale -> RGB by channel copy)
MIN_PIXELS = IMAGE_SIZE * IMAGE_SIZE
MAX_PIXELS = IMAGE_SIZE * IMAGE_SIZE
EXPECTED_GRID_THW = (1, 32, 32)  # 16-px patches
EXPECTED_TOKENS_PER_IMAGE = 256  # after 2x2 merge
GRAY_VALUE = 128                 # uniform-gray control image, IMAGE_SIZE x IMAGE_SIZE, same SINGLE_PROMPT
GRAY_N_RUNS = 40                 # one control image, run 40 times (identical by construction; task asks for 40)

# ---- decoding ----
GEN_KWARGS = dict(do_sample=False, max_new_tokens=32, temperature=None, top_p=None, top_k=None)
SEED = 42

# ---- parsing ----
SINGLE_LABELS = ("LOWER_DENSITY", "HIGHER_DENSITY", "UNSURE")
PAIR_LABELS = ("A", "B", "UNSURE")
# PRIMARY metric uses STRICT parsing; LENIENT is reported as secondary only.
PRIMARY_PARSE = "strict"
# strict single: normalized output == one label
# strict pair  : normalized output in {A, B, UNSURE} or "MAMMOGRAM A/B" / "IMAGE A/B"
# lenient single: exactly one distinct label token appears anywhere in the output
# lenient pair  : exactly one distinct "MAMMOGRAM|IMAGE A/B" mention, or output starts with "A"/"B" + non-letter
#                 and the other letter does not appear later as a standalone token
# everything else -> MALFORMED. UNSURE and MALFORMED count as incorrect in accuracy metrics.
