# Paired follow-up comparisons

All effects are percentage points per 100 questions. Retention and acquisition use the unmodified student of the same size on the same test. Brackets give 95% paired question intervals, conditional on the observed training orders. The interaction subtracts the second simple effect from the first. Individual comparisons and order variation are stored in contrasts.json.

The matched cells replace 1,875 prompts with each named subject. Both replaces 3,750. The physics75 and json75 conditions replace all 3,750 with one subject and use full answers.

| Comparison | Orders | Retained | Acquired | Accuracy |
|---|---:|---:|---:|---:|
| Matched, both minus neither | 3 | -19.44 [-25.70, -13.54] | +2.43 [-3.99, +8.85] | -17.01 [-25.87, -7.99] |
| Matched, physics minus neither | 3 | -17.71 [-23.78, -11.98] | +4.86 [-0.87, +10.59] | -12.85 [-21.18, -4.51] |
| Matched, json minus neither | 3 | -12.85 [-16.67, -9.20] | -3.82 [-7.81, +0.17] | -16.67 [-22.05, -11.28] |
| Matched, both minus json | 3 | -6.60 [-11.11, -2.08] | +6.25 [+1.56, +11.11] | -0.35 [-6.94, +6.42] |
| Matched, both minus physics | 3 | -1.74 [-3.47, -0.00] | -2.43 [-4.17, -0.69] | -4.17 [-6.60, -1.74] |
| Matched, physics minus json | 3 | -4.86 [-9.20, -0.52] | +8.68 [+4.51, +13.02] | +3.82 [-2.43, +9.90] |
| Physics by JSON interaction | 3 | +11.11 [+7.29, +15.10] | +1.39 [-2.60, +5.38] | +12.50 [+6.94, +18.06] |
| Full, physics75 minus mixed | 3 | +7.81 [+4.86, +10.94] | +5.73 [+2.78, +8.68] | +13.54 [+9.55, +17.53] |
| Full, json75 minus mixed | 3 | -9.72 [-13.37, -6.08] | -17.71 [-22.40, -13.19] | -27.43 [-32.64, -22.22] |
| Full, physics75 minus json75 | 3 | +17.53 [+13.02, +22.22] | +23.44 [+18.40, +28.65] | +40.97 [+35.24, +46.53] |
| large, heldout, mixed minus broad | 3 | -0.87 [-3.12, +1.39] | +0.17 [-1.74, +2.08] | -0.69 [-3.65, +2.26] |
| small, extra, mixed minus broad | 3 | -0.52 [-3.99, +2.95] | +1.91 [-1.22, +5.38] | +1.39 [-3.30, +6.25] |
| large, extra, mixed minus broad | 3 | -1.22 [-2.78, +0.17] | -0.87 [-2.60, +0.52] | -2.08 [-4.34, +0.00] |
| small, gsm, mixed minus broad | 3 | +2.08 [-1.39, +5.90] | +2.26 [-2.60, +6.94] | +4.34 [-1.56, +10.24] |
| large, gsm, mixed minus broad | 3 | +4.86 [+1.04, +8.85] | +3.47 [+0.35, +6.77] | +8.33 [+3.47, +13.19] |
| Corpus initial, mixed minus broad | 1 | -18.23 [-24.48, -11.98] | +9.38 [+2.08, +17.19] | -8.85 [-18.75, +1.56] |
| Corpus draw1, mixed minus broad | 1 | -15.62 [-22.40, -8.85] | -8.85 [-14.58, -3.12] | -24.48 [-32.81, -16.15] |
| Corpus draw2, mixed minus broad | 1 | -18.23 [-24.48, -11.98] | -3.65 [-10.42, +3.12] | -21.88 [-30.73, -13.02] |
| short, gold minus sampled | 3 | +0.35 [+0.00, +0.87] | +0.17 [+0.00, +0.52] | +0.52 [+0.00, +1.22] |
| worked, gold minus sampled | 3 | -0.17 [-1.22, +0.87] | -0.35 [-1.22, +0.52] | -0.52 [-1.91, +0.70] |
| context, gold minus sampled | 3 | +0.00 [-0.52, +0.52] | +0.00 [+0.00, +0.00] | +0.00 [-0.52, +0.52] |
| sampled, worked minus short | 3 | +14.06 [+9.20, +19.10] | +18.06 [+13.02, +23.44] | +32.12 [+25.69, +38.72] |
| sampled, context minus short | 3 | -1.22 [-3.30, +0.87] | -0.52 [-1.56, +0.00] | -1.74 [-4.17, +0.52] |
| sampled, worked minus context | 3 | +15.28 [+10.59, +20.31] | +18.58 [+13.37, +24.13] | +33.85 [+27.43, +40.45] |
| gold, worked minus short | 3 | +13.54 [+8.85, +18.40] | +17.53 [+12.50, +22.92] | +31.08 [+24.65, +37.67] |
| gold, context minus short | 3 | -1.56 [-3.82, +0.52] | -0.69 [-1.91, +0.00] | -2.26 [-4.69, -0.00] |
| gold, worked minus context | 3 | +15.10 [+10.42, +20.14] | +18.23 [+13.19, +23.61] | +33.33 [+27.08, +39.93] |
| Correction interaction, worked minus short | 3 | -0.52 [-1.74, +0.52] | -0.52 [-1.39, +0.35] | -1.04 [-2.43, +0.35] |
| Correction interaction, context minus short | 3 | -0.35 [-1.04, +0.35] | -0.17 [-0.52, +0.00] | -0.52 [-1.39, +0.17] |
