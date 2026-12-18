# Tuning grid: co-tuned surround CSI in GR (04e/04f)

CSI = collinear - perpendicular mean noise correlation in the surround ((20, 50) deg), co-tuned pairs (delta ori 0-22.5), per session; t = mean / SEM across sessions. Positive = stronger along the preferred orientation.

## dF: top and bottom 10 configurations

| source | filter_name | mean PM-PM | mean V1-V1 | n_pairs_ses PM-PM | n_pairs_ses V1-V1 | t PM-PM | t V1-V1 | t mean |
|---|---|---|---|---|---|---|---|---|
| rot argmax | dori argmax | OSI top 25% | 0.003265 | -0.004665 | 278.5 | 4987 | 1.267 | -3.124 | -0.9283 |
| rot vonmises | dori argmax | OSI top 25% | 0.005493 | -0.004669 | 278.5 | 4987 | 1.114 | -3.246 | -1.066 |
| rot vonmises | dori argmax | vm_pref_dir_sd top 25% | -0.001201 | -0.01016 | 227.9 | 7291 | -0.1537 | -2.038 | -1.096 |
| rot vonmises | dori vonmises | OSI top 25% | 0.003922 | -0.004623 | 196.6 | 3338 | 0.4751 | -3.335 | -1.43 |
| rot argmax | dori argmax | vm_pref_dir_sd top 25% | -0.001081 | -0.01073 | 227.9 | 7291 | -0.1927 | -2.67 | -1.432 |
| rot vonmises | dori vonmises | tuning_var top 25% | -0.001996 | -0.01989 | 192.3 | 4116 | -0.321 | -2.736 | -1.529 |
| rot vonmises | dori vonmises | tuning_var top 50% | -0.0002117 | -0.0104 | 985.3 | 1.371e+04 | -0.03404 | -3.053 | -1.543 |
| rot argmax | dori vonmises | gOSI top 75% | 0.0002154 | -0.005484 | 2873 | 2.215e+04 | 0.06439 | -3.156 | -1.546 |
| rot vonmises | dori vonmises | vm_pref_ori_sd top 75% | -0.001807 | -0.006825 | 2572 | 2.506e+04 | -0.456 | -2.656 | -1.556 |
| rot vonmises | dori vonmises | gOSI top 50% | -0.006569 | -0.008836 | 1184 | 1.093e+04 | -1.008 | -2.118 | -1.563 |
| rot argmax | dori vonmises | OSI top 75% | -0.00188 | -0.004965 | 2523 | 2.311e+04 | -0.969 | -5.394 | -3.182 |
| rot vonmises | dori argmax | vm_r2_cv top 25% | -0.01135 | -0.02056 | 322.7 | 5258 | -2.461 | -3.953 | -3.207 |
| rot vonmises | dori vonmises | vm_r2_cv top 25% | -0.01919 | -0.02678 | 227.7 | 3486 | -1.987 | -4.482 | -3.234 |
| rot vonmises | dori argmax | vm_pref_ori_sd top 25% | -0.01127 | -0.01633 | 256.9 | 7144 | -1.849 | -4.78 | -3.314 |
| rot vonmises | dori argmax | vm_pref_dir_sd top 50% | -0.002578 | -0.007566 | 1409 | 1.914e+04 | -0.586 | -6.058 | -3.322 |
| rot argmax | dori argmax | OSI top 50% | -0.003927 | -0.005586 | 1361 | 1.701e+04 | -1.541 | -5.259 | -3.4 |
| rot argmax | dori argmax | OSI top 75% | -0.002426 | -0.00555 | 3611 | 3.439e+04 | -1.306 | -5.8 | -3.553 |
| rot vonmises | dori argmax | OSI top 75% | -0.002058 | -0.005352 | 3611 | 3.439e+04 | -0.8595 | -6.36 | -3.61 |
| rot argmax | dori argmax | vm_pref_dir_sd top 50% | -0.004136 | -0.007677 | 1409 | 1.914e+04 | -1.111 | -6.231 | -3.671 |
| rot argmax | dori argmax | vm_r2_cv top 25% | -0.01082 | -0.02299 | 322.7 | 5258 | -2.407 | -4.941 | -3.674 |

## deconv: top and bottom 10 configurations

| source | filter_name | mean PM-PM | mean V1-V1 | n_pairs_ses PM-PM | n_pairs_ses V1-V1 | t PM-PM | t V1-V1 | t mean |
|---|---|---|---|---|---|---|---|---|
| rot argmax | dori argmax | OSI top 25% | 0.004552 | -0.00462 | 250.4 | 5387 | 4.853 | -3.505 | 0.6742 |
| rot vonmises | dori vonmises | OSI top 25% | 0.008723 | -0.005226 | 177.2 | 3592 | 3.393 | -4.345 | -0.4759 |
| rot vonmises | dori vonmises | gOSI top 75% | 0.0003279 | -0.005317 | 2890 | 2.217e+04 | 0.09745 | -2.415 | -1.159 |
| rot argmax | dori vonmises | gOSI top 75% | 0.002069 | -0.0053 | 2890 | 2.217e+04 | 0.8958 | -3.223 | -1.164 |
| rot vonmises | dori vonmises | tuning_var top 50% | 0.001164 | -0.009468 | 1024 | 1.334e+04 | 0.2678 | -2.757 | -1.245 |
| rot argmax | dori vonmises | tuning_var top 75% | 0.002274 | -0.006204 | 2698 | 2.482e+04 | 0.8658 | -3.471 | -1.303 |
| rot vonmises | dori vonmises | tuning_var top 75% | 0.001128 | -0.006261 | 2698 | 2.482e+04 | 0.3326 | -3.075 | -1.371 |
| rot vonmises | dori argmax | OSI top 25% | 0.003256 | -0.004545 | 250.4 | 5387 | 1.118 | -3.901 | -1.391 |
| rot vonmises | dori vonmises | vm_r2_cv top 75% | 0.0005167 | -0.006689 | 2676 | 2.401e+04 | 0.172 | -2.988 | -1.408 |
| rot vonmises | dori vonmises | vm_r2_cv top 50% | -0.000795 | -0.008725 | 1141 | 1.219e+04 | -0.2084 | -2.623 | -1.416 |
| rot argmax | dori argmax | gOSI top 25% | -0.005235 | -0.0171 | 300.9 | 5581 | -1.06 | -4.648 | -2.854 |
| rot argmax | dori argmax | vm_pref_dir_sd top 25% | -0.006139 | -0.01032 | 227 | 7223 | -1.254 | -4.468 | -2.861 |
| rot argmax | dori vonmises | vm_r2_cv top 25% | -0.007187 | -0.01959 | 242.8 | 3542 | -1.622 | -4.384 | -3.003 |
| rot vonmises | dori vonmises | vm_r2_cv top 25% | -0.008194 | -0.02012 | 242.8 | 3542 | -1.97 | -4.27 | -3.12 |
| rot vonmises | dori argmax | OSI top 50% | -0.002439 | -0.004291 | 1339 | 1.789e+04 | -1.626 | -4.708 | -3.167 |
| rot argmax | dori vonmises | OSI top 50% | -0.002108 | -0.004312 | 926.3 | 1.196e+04 | -1.433 | -5.022 | -3.228 |
| rot vonmises | dori argmax | vm_r2_cv top 25% | -0.006364 | -0.0159 | 347.9 | 5328 | -1.975 | -4.486 | -3.231 |
| rot argmax | dori argmax | vm_r2_cv top 25% | -0.00687 | -0.018 | 347.9 | 5328 | -2.633 | -5.193 | -3.913 |
| rot argmax | dori vonmises | vm_pref_dir_sd top 25% | -0.008892 | -0.0122 | 157.9 | 4766 | -4.263 | -4.038 | -4.15 |
| rot vonmises | dori vonmises | vm_pref_dir_sd top 25% | -0.00826 | -0.01342 | 157.9 | 4766 | -5.097 | -4.451 | -4.774 |
