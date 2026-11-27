# Task 2 summary (vlm_test)

n = 40 images (20 lower, 20 higher). UNSURE and MALFORMED count as incorrect.

## Single image: CNN vs VLM

| model | bal_acc | acc | recall_lower | recall_higher | unsure | malformed |
|---|---|---|---|---|---|---|
| CNN (ResNet-18 head) | 0.825 | 0.825 | 0.850 | 0.800 | - | - |
| VLM strict (primary) | 0.475 | 0.475 | 0.000 | 0.950 | 0.000 | 0.000 |
| VLM lenient (secondary) | 0.475 | 0.475 | 0.000 | 0.950 | 0.000 | 0.000 |

VLM output counts (strict): {'HIGHER_DENSITY': 39, 'LOWER_DENSITY': 1}

## Gray control (one 512x512 image of value 128, repeated)

- runs: 40, distinct raw outputs: 1
- definite answer (LOWER/HIGHER) rate, strict: 0.000
- outputs: {'UNSURE': 40}

## Image-order test

- correct pairs (higher image chosen in BOTH orders): 0/20
- correct single runs: 14/40
- same position in both orders (content-independent): 12/20
- chose A among A/B answers: 0.032; choices: {'B': 30, 'MALFORMED': 9, 'A': 1}
- lenient: correct pairs 0/20

## CNN vs VLM agreement (strict)

| cnn_correct | VLM correct | VLM wrong |
|---|---|---|
| CNN correct | 15 | 18 |
| CNN wrong | 4 | 3 |

## Disagreements / failures

| image_id | density | label | cnn_prob_high | cnn_pred | raw | parsed_strict | agreement |
|---|---|---|---|---|---|---|---|
| Mass-Test_P_00017_LEFT_CC | 2 | 0 | 0.088 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00147_RIGHT_CC | 2 | 0 | 0.052 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00278_RIGHT_CC | 2 | 0 | 0.130 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00343_LEFT_CC | 2 | 0 | 0.316 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00379_LEFT_CC | 3 | 1 | 0.431 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | VLM only |
| Mass-Test_P_00429_LEFT_CC | 2 | 0 | 0.146 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00481_RIGHT_CC | 2 | 0 | 0.384 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00516_LEFT_CC | 2 | 0 | 0.367 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00544_LEFT_CC | 2 | 0 | 0.800 | 1 | HIGHER_DENSITY | HIGHER_DENSITY | both wrong |
| Mass-Test_P_00636_RIGHT_CC | 2 | 0 | 0.764 | 1 | HIGHER_DENSITY | HIGHER_DENSITY | both wrong |
| Mass-Test_P_00677_RIGHT_CC | 2 | 0 | 0.161 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00707_RIGHT_CC | 2 | 0 | 0.082 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00766_LEFT_CC | 3 | 1 | 0.377 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | VLM only |
| Mass-Test_P_00837_RIGHT_CC | 4 | 1 | 0.305 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | VLM only |
| Mass-Test_P_00882_RIGHT_CC | 2 | 0 | 0.019 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_00951_LEFT_CC | 1 | 0 | 0.006 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01101_LEFT_CC | 2 | 0 | 0.165 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01257_RIGHT_CC | 2 | 0 | 0.536 | 1 | HIGHER_DENSITY | HIGHER_DENSITY | both wrong |
| Mass-Test_P_01316_RIGHT_CC | 2 | 0 | 0.025 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01322_RIGHT_CC | 4 | 1 | 0.162 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | VLM only |
| Mass-Test_P_01331_LEFT_CC | 2 | 0 | 0.238 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01416_RIGHT_CC | 1 | 0 | 0.012 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01673_RIGHT_CC | 2 | 0 | 0.474 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
| Mass-Test_P_01716_RIGHT_CC | 3 | 1 | 0.846 | 1 | LOWER_DENSITY | LOWER_DENSITY | CNN only |
| Mass-Test_P_01787_LEFT_CC | 1 | 0 | 0.005 | 0 | HIGHER_DENSITY | HIGHER_DENSITY | CNN only |
