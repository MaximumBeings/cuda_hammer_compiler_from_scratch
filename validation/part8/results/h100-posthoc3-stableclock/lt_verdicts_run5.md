| criterion | verdict | evidence |
|---|---|---|
| A1 | PASS | all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): TESTED_PASS; 0 aligned fixtures refused |
| A2 | PASS | bitwise, whole-algorithm and kernel-sequence identity in 2 process(es); nsys kernel names: MANUAL |
| A3 | PASS | plans equal keys in every process; nothing created inside a capture |
| A4 | UNDECIDED | a batch's SM clock drifted by more than 5 percent |
| A5 | PASS | D1: PASS (upper bounds [0.05925559997558594, 0.06291961669921875, 0.06781959533691406]); D2: PASS (upper bounds [0.04728126525878906, 0.05525016784667969, 0.0537261962890625]) |
| A6 | PASS | P1 PASS, D1 PASS, D2 PASS; the incumbent's error is in the JSON (relu reference; elements that carry information are counted) |
| A7 | PASS | graph replay equals eager, nothing created under capture; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace) |
| A8 | PASS | no silent wrong outputs, no errors |
