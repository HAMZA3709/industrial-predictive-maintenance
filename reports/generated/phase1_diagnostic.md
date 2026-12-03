# Phase 1 — Diagnostic des datasets

## FD001 (NASA C-MAPSS)

|              |      mean |     std |       min |       max |   n_unique | dtype   | constant   |
|:-------------|----------:|--------:|----------:|----------:|-----------:|:--------|:-----------|
| engine_id    |   51.5066 | 29.2276 |    1      |  100      |        100 | int64   | False      |
| cycle        |  108.808  | 68.881  |    1      |  362      |        362 | int64   | False      |
| op_setting_1 |   -0      |  0.0022 |   -0.0087 |    0.0087 |        158 | float64 | False      |
| op_setting_2 |    0      |  0.0003 |   -0.0006 |    0.0006 |         13 | float64 | False      |
| op_setting_3 |  100      |  0      |  100      |  100      |          1 | float64 | True       |
| sensor_1     |  518.67   |  0      |  518.67   |  518.67   |          1 | float64 | True       |
| sensor_2     |  642.681  |  0.5001 |  641.21   |  644.53   |        310 | float64 | False      |
| sensor_3     | 1590.52   |  6.1311 | 1571.04   | 1616.91   |       3012 | float64 | False      |
| sensor_4     | 1408.93   |  9.0006 | 1382.25   | 1441.49   |       4051 | float64 | False      |
| sensor_5     |   14.62   |  0      |   14.62   |   14.62   |          1 | float64 | True       |
| sensor_6     |   21.6098 |  0.0014 |   21.6    |   21.61   |          2 | float64 | False      |
| sensor_7     |  553.368  |  0.8851 |  549.85   |  556.06   |        513 | float64 | False      |
| sensor_8     | 2388.1    |  0.071  | 2387.9    | 2388.56   |         53 | float64 | False      |
| sensor_9     | 9065.24   | 22.0829 | 9021.73   | 9244.59   |       6403 | float64 | False      |
| sensor_10    |    1.3    |  0      |    1.3    |    1.3    |          1 | float64 | True       |
| sensor_11    |   47.5412 |  0.2671 |   46.85   |   48.53   |        159 | float64 | False      |
| sensor_12    |  521.413  |  0.7376 |  518.69   |  523.38   |        427 | float64 | False      |
| sensor_13    | 2388.1    |  0.0719 | 2387.88   | 2388.56   |         56 | float64 | False      |
| sensor_14    | 8143.75   | 19.0762 | 8099.94   | 8293.72   |       6078 | float64 | False      |
| sensor_15    |    8.4421 |  0.0375 |    8.3249 |    8.5848 |       1918 | float64 | False      |
| sensor_16    |    0.03   |  0      |    0.03   |    0.03   |          1 | float64 | True       |
| sensor_17    |  393.211  |  1.5488 |  388      |  400      |         13 | int64   | False      |
| sensor_18    | 2388      |  0      | 2388      | 2388      |          1 | int64   | True       |
| sensor_19    |  100      |  0      |  100      |  100      |          1 | float64 | True       |
| sensor_20    |   38.8163 |  0.1807 |   38.14   |   39.43   |        120 | float64 | False      |
| sensor_21    |   23.2897 |  0.1083 |   22.8942 |   23.6184 |       4745 | float64 | False      |


## induction_OTG_motor

|                                |      mean |       std |       min |        max |   n_unique | dtype   | constant   |
|:-------------------------------|----------:|----------:|----------:|-----------:|-----------:|:--------|:-----------|
| DC_Bus_Voltage                 |  314.724  |    3.4769 |  302.782  |   324.714  |      11500 | float64 | False      |
| Frequency                      |   48.5724 |    0.9511 |   45.8756 |    51.1069 |      11500 | float64 | False      |
| High_Resolution_Output_Current |   70.0899 |   16.8913 |   21.8444 |   127.855  |      11500 | float64 | False      |
| Output_Current                 |    7.0038 |    1.64   |    2.4774 |    12.3796 |      11500 | float64 | False      |
| Output_Voltage                 |  214.651  |    5.2912 |  198.183  |   229.363  |      11500 | float64 | False      |
| Speed                          | 1370.11   |   83.3466 | 1153.57   |  1549.43   |      11500 | float64 | False      |
| Temperature                    |   46.6758 |   12.4425 |   21.0256 |    85.5246 |      11500 | float64 | False      |
| RUL_hours                      | 7204.13   | 6570.39   |    0      | 22079.9    |       9769 | float64 | False      |
| Load_Index                     |    0.0052 |    0.0014 |    0.0017 |     0.0103 |      11500 | float64 | False      |
| Power                          | 1499.21   |  333.526  |  541.509  |  2636.15   |      11500 | float64 | False      |
| Thermal_Load                   |  337.397  |  149.593  |   76.402  |   909.203  |      11500 | float64 | False      |

