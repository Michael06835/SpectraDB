# Line C · C8 工作单元 B 正式报告（Validation-only）

> 分类：FORMAL_VALIDATION_EXPLORATORY；2000 次冻结 draw；Test 列 NOT EXECUTED。

## 来源核验

| 阶段 | report SHA | effects SHA |
|---|---|---|
| C2-VERIFY-R1 | OK | OK |
| C3-C4-ANALYSIS | OK | OK |
| C5-ANALYSIS | OK | OK |
| C6-ANALYSIS | OK | OK |
| C7-ANALYSIS | OK | OK |

## T1 条件点指标

180 条件，见 `T1_condition_metrics.csv`。

## T2–T5 正式配对统计（2000 draws）

| Task | Family | 对照 | 效应 | 95% CI | n_valid |
|---|---|---|---:|---|---:|
| Shared14 | F1 | linear3-best | +0.019123 | [+0.008839, +0.051006] | 1963 |
| Shared14 | F1 | mlp3-best | +0.022486 | [+0.011323, +0.066770] | 1963 |
| Shared14 | F1 | sample-best | +0.009144 | [-0.002228, +0.055075] | 1963 |
| Shared14 | F1 | label-best | +0.018795 | [+0.007449, +0.049586] | 1963 |
| Shared14 | F1 | chem-best | +0.019848 | [+0.008614, +0.063555] | 1963 |
| Shared14 | F1 | avg3-best | +0.009059 | [+0.001782, +0.022581] | 1963 |
| Shared14 | F1 | sample-static | -0.009790 | [-0.015018, -0.006886] | 1963 |
| Shared14 | F1 | label-sample | +0.009651 | [-0.005464, +0.016122] | 1963 |
| Shared14 | F2 | mlp3-mlp2 | +0.003144 | [+0.000889, +0.005536] | 1963 |
| Shared14 | F2 | linear3-linear2 | +0.003665 | [+0.000888, +0.009318] | 1963 |
| Shared14 | F2 | avg3-avg2 | -0.002618 | [-0.008207, -0.000969] | 1963 |
| Shared14 | F3 | chem-matched | +0.000743 | [-0.000665, +0.002480] | 1963 |
| Shared14 | F3 | chem-perm_infer | +0.001667 | [+0.000152, +0.002867] | 1963 |
| Shared14 | F3 | chem-perm_train | +0.001548 | [-0.000206, +0.003754] | 1963 |
| Shared14 | F5 | aux01-aux0 | -0.000051 | [-0.001310, +0.001072] | 1963 |
| Shared14 | F5 | aux03-aux0 | +0.000207 | [-0.011547, +0.001654] | 1963 |
| Shared14 | F5 | aux10-aux0 | +0.000254 | [-0.005825, +0.002112] | 1963 |
| Shared14 | F5 | auxchem03-auxchem0 | +0.000957 | [-0.006757, +0.003076] | 1963 |
| Shared14 | HC3 | sample-capacity | -0.011599 | [-0.017656, -0.000245] | 1963 |
| Shared14 | EXPLORATORY | capacity-mlp3 | -0.001743 | [-0.008484, +0.000171] | 1963 |
| Shared14 | EXPLORATORY | capacity-best | +0.020743 | [+0.010820, +0.057106] | 1963 |
| Shared14 | EXPLORATORY | proj-mlp3 | -0.000838 | [-0.002083, -0.000119] | 1963 |
| Shared14 | EXPLORATORY | proj-linear3 | +0.002525 | [-0.000026, +0.011171] | 1963 |
| Shared14 | EXPLORATORY | proj-static | +0.002714 | [-0.000335, +0.004950] | 1963 |
| Shared14 | EXPLORATORY | proj-sample | +0.012504 | [+0.007597, +0.018095] | 1963 |
| Shared14 | EXPLORATORY | proj-best | +0.021648 | [+0.010638, +0.066493] | 1963 |
| Shared14 | EXPLORATORY | attention-best | +0.015010 | [+0.005983, +0.039791] | 1963 |
| Shared14 | EXPLORATORY | chem_sample-best | +0.014157 | [+0.003516, +0.063829] | 1963 |
| Shared14 | F4 | delta_chem | +0.006392 | [+0.000428, +0.010708] | 1963 |
| Shared14 | F4 | delta_mitigation | +0.003248 | [-0.000912, +0.006118] | 1963 |
| UVSPEC15 | F1 | linear3-best | +0.018127 | [+0.010900, +0.026534] | 2000 |
| UVSPEC15 | F1 | mlp3-best | +0.024996 | [+0.015350, +0.035421] | 2000 |
| UVSPEC15 | F1 | sample-best | +0.012625 | [+0.007144, +0.018044] | 2000 |
| UVSPEC15 | F1 | label-best | +0.010064 | [+0.004421, +0.017014] | 2000 |
| UVSPEC15 | F1 | chem-best | +0.006566 | [+0.001115, +0.012789] | 2000 |
| UVSPEC15 | F1 | avg3-best | +0.010646 | [+0.005503, +0.017653] | 2000 |
| UVSPEC15 | F1 | sample-static | -0.008129 | [-0.013595, -0.003780] | 2000 |
| UVSPEC15 | F1 | label-sample | -0.002562 | [-0.005007, +0.001271] | 2000 |
| UVSPEC15 | F2 | mlp3-mlp2 | +0.003724 | [+0.002089, +0.005708] | 2000 |
| UVSPEC15 | F2 | linear3-linear2 | +0.004545 | [+0.002121, +0.006912] | 2000 |
| UVSPEC15 | F2 | avg3-avg2 | -0.006739 | [-0.010543, -0.001683] | 2000 |
| UVSPEC15 | F3 | chem-matched | -0.001385 | [-0.003641, +0.000917] | 2000 |
| UVSPEC15 | F3 | chem-perm_infer | +0.001640 | [+0.000880, +0.002699] | 2000 |
| UVSPEC15 | F3 | chem-perm_train | -0.000654 | [-0.002579, +0.001654] | 2000 |
| UVSPEC15 | F5 | aux01-aux0 | +0.000958 | [+0.000142, +0.001846] | 2000 |
| UVSPEC15 | F5 | aux03-aux0 | +0.000857 | [-0.000157, +0.001825] | 2000 |
| UVSPEC15 | F5 | aux10-aux0 | +0.000520 | [-0.000601, +0.001551] | 2000 |
| UVSPEC15 | F5 | auxchem03-auxchem0 | -0.001657 | [-0.004668, +0.001033] | 2000 |
| UVSPEC15 | HC3 | sample-capacity | -0.011653 | [-0.017207, -0.006566] | 2000 |
| UVSPEC15 | EXPLORATORY | capacity-mlp3 | -0.000718 | [-0.001642, +0.000055] | 2000 |
| UVSPEC15 | EXPLORATORY | capacity-best | +0.024278 | [+0.015037, +0.033863] | 2000 |
| UVSPEC15 | EXPLORATORY | proj-mlp3 | -0.002048 | [-0.002983, -0.000773] | 2000 |
| UVSPEC15 | EXPLORATORY | proj-linear3 | +0.004820 | [+0.002304, +0.007506] | 2000 |
| UVSPEC15 | EXPLORATORY | proj-static | +0.002194 | [+0.001306, +0.003180] | 2000 |
| UVSPEC15 | EXPLORATORY | proj-sample | +0.010322 | [+0.005293, +0.016606] | 2000 |
| UVSPEC15 | EXPLORATORY | proj-best | +0.022948 | [+0.014200, +0.033159] | 2000 |
| UVSPEC15 | EXPLORATORY | attention-best | +0.015706 | [+0.009079, +0.022958] | 2000 |
| UVSPEC15 | EXPLORATORY | chem_sample-best | +0.012080 | [+0.006912, +0.017349] | 2000 |
| UVSPEC15 | F4 | delta_chem | +0.001066 | [-0.002341, +0.004307] | 2000 |
| UVSPEC15 | F4 | delta_mitigation | -0.002658 | [-0.006647, +0.001142] | 2000 |

## T6 逐标签

状态：逐标签 AP 正式 CI 复用；F1 定向补充未在本轮执行；资产存在：True。

## T7 Train/Validation/Test

Train 采用固定 20000 行诊断（RNG 20261208），C2 使用补充表；Test 全部 NOT EXECUTED。

## T8 参数

见 `T8_parameters.csv`。

## T9 Gate 与子群

见 `T9_gate_correlations.csv`、`T9_subgroups.csv`；Gate 权重不等于因果化学贡献。

## T10 遮蔽

见 `T10_mask_interventions.csv`（Validation-only）。

## S1 敏感性

完整标签集支持度加权 Macro-AP 与 Shared14 排除 nitro 分别报告；UVSPEC15 排除 nitro 记 N/A。

## HC1–HC6 与 C6-AUX

```json
{
  "HC1": {
    "Shared14": {
      "supported": true,
      "wins": [
        "linear3-best",
        "mlp3-best",
        "label-best",
        "chem-best",
        "avg3-best"
      ],
      "status": "PROVISIONAL_SUPPORTED"
    },
    "UVSPEC15": {
      "supported": true,
      "wins": [
        "linear3-best",
        "mlp3-best",
        "sample-best",
        "label-best",
        "chem-best",
        "avg3-best"
      ],
      "status": "PROVISIONAL_SUPPORTED"
    }
  },
  "HC2": {
    "Shared14": {
      "mlp3-mlp2": {
        "delta": 0.0031438224385383,
        "ci": [
          0.0008885089339741636,
          0.005535766731420877
        ],
        "dir": "positive"
      },
      "linear3-linear2": {
        "delta": 0.003664835528734,
        "ci": [
          0.0008878801469796749,
          0.009318424769716845
        ],
        "dir": "positive"
      },
      "avg3-avg2": {
        "delta": -0.0026180457767989,
        "ci": [
          -0.008206877898138886,
          -0.0009689180624532552
        ],
        "dir": "negative"
      }
    },
    "UVSPEC15": {
      "mlp3-mlp2": {
        "delta": 0.0037239681379726,
        "ci": [
          0.0020885661736452844,
          0.005708398846288046
        ],
        "dir": "positive"
      },
      "linear3-linear2": {
        "delta": 0.0045453538699071,
        "ci": [
          0.002121041558034442,
          0.0069116049760004124
        ],
        "dir": "positive"
      },
      "avg3-avg2": {
        "delta": -0.0067392624264024,
        "ci": [
          -0.010543000918208529,
          -0.0016832363234424365
        ],
        "dir": "negative"
      }
    }
  },
  "HC3": {
    "Shared14": {
      "delta": -0.0115993874048127,
      "ci": [
        -0.017656183284613887,
        -0.0002451852410458843
      ],
      "dir": "negative"
    },
    "UVSPEC15": {
      "delta": -0.0116525529026306,
      "ci": [
        -0.01720705280744396,
        -0.006566020415073162
      ],
      "dir": "negative"
    }
  },
  "HC4": {
    "Shared14": {
      "chem-matched": {
        "delta": 0.0007429859787759,
        "ci": [
          -0.0006646120328654691,
          0.0024799916977797615
        ],
        "dir": "ns"
      },
      "chem-perm_infer": {
        "delta": 0.0016667579079775,
        "ci": [
          0.0001517292492079214,
          0.002867129182135825
        ],
        "dir": "positive"
      },
      "chem-perm_train": {
        "delta": 0.0015482797095056,
        "ci": [
          -0.00020625300957877174,
          0.003754045247512685
        ],
        "dir": "ns"
      }
    },
    "UVSPEC15": {
      "chem-matched": {
        "delta": -0.0013849581207259,
        "ci": [
          -0.003640596956519651,
          0.0009167251913806759
        ],
        "dir": "ns"
      },
      "chem-perm_infer": {
        "delta": 0.0016401818768602,
        "ci": [
          0.0008801965532331923,
          0.002698798304311531
        ],
        "dir": "positive"
      },
      "chem-perm_train": {
        "delta": -0.0006544549886493,
        "ci": [
          -0.0025785155824715688,
          0.001653761716810528
        ],
        "dir": "ns"
      }
    }
  },
  "HC5": {
    "status": "DESCRIPTIVE",
    "note": "Gate 权重非因果贡献；见 T9"
  },
  "HC6": {
    "Shared14": {
      "delta_concat": 0.0031438224385383,
      "ci": [
        0.0008885089339741636,
        0.005535766731420877
      ],
      "status": "NOT_APPLICABLE"
    },
    "UVSPEC15": {
      "delta_concat": 0.0037239681379726,
      "ci": [
        0.0020885661736452844,
        0.005708398846288046
      ],
      "status": "NOT_APPLICABLE"
    }
  },
  "C6_AUX": [
    {
      "task": "Shared14",
      "contrast": "aux01-aux0",
      "delta": -5.139641283406308e-05,
      "ci": [
        -0.0013100863149797968,
        0.0010715063983424149
      ],
      "dir": "ns"
    },
    {
      "task": "Shared14",
      "contrast": "aux03-aux0",
      "delta": 0.000206734668815,
      "ci": [
```

全部结论为 exploratory / provisional，未经多重比较校正。