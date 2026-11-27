# Task 2 summary (vlm_dryrun)

n = 10 images (5 lower, 5 higher). UNSURE and MALFORMED count as incorrect.

## Single image: CNN vs VLM

| model | bal_acc | acc | recall_lower | recall_higher | unsure | malformed |
|---|---|---|---|---|---|---|
| CNN (ResNet-18 head) | 0.600 | 0.600 | 0.600 | 0.600 | - | - |
| VLM strict (primary) | 0.500 | 0.500 | 0.200 | 0.800 | 0.000 | 0.000 |
| VLM lenient (secondary) | 0.500 | 0.500 | 0.200 | 0.800 | 0.000 | 0.000 |

VLM output counts (strict): {'HIGHER_DENSITY': 8, 'LOWER_DENSITY': 2}

## Gray control (one 512x512 image of value 128, repeated)

- runs: 10, distinct raw outputs: 1
- definite answer (LOWER/HIGHER) rate, strict: 0.000
- outputs: {'UNSURE': 10}

## Image-order test

- correct pairs (higher image chosen in BOTH orders): 1/5
- correct single runs: 3/10
- same position in both orders (content-independent): 0/5
- chose A among A/B answers: 0.375; choices: {'B': 5, 'A': 3, 'MALFORMED': 2}
- lenient: correct pairs 1/5

## CNN vs VLM agreement (strict)

| cnn_correct | VLM correct | VLM wrong |
|---|---|---|
| CNN correct | 4 | 2 |
| CNN wrong | 1 | 3 |

## Disagreements / failures

| image_id | density | label | cnn_prob_high | cnn_pred | raw | parsed_strict | agreement |
|---|---|---|---|---|---|---|---|
| Mass-Training_P_00044_RIGHT_CC | 2 | 0 | 0.612 | 1 | HIGHER_DENSITY | HIGHER_DENSITY | both wrong |
| Mass-Training_P_00417_RIGHT_CC | 3 | 1 | 0.487 | 0 | LOWER_DENSITY | LOWER_DENSITY | both wrong |
| Mass-Training_P_00462_LEFT_CC | 2 | 0 | 0.582 | 1 | HIGHER_DENSITY | HIGHER_DENSITY | both wrong |
| Mass-Training_P_00471_RIGHT_CC | 3 | 1 | 0.407 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | VLM only |
| Mass-Training_P_01048_RIGHT_CC | 2 | 0 | 0.484 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Training_P_01250_RIGHT_CC | 2 | 0 | 0.465 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
