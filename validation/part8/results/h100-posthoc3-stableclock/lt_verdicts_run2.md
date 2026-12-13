| criterion | verdict | evidence |
|---|---|---|
| A1 | PASS | all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): TESTED_PASS; 0 aligned fixtures refused |
| A2 | PASS | bitwise, whole-algorithm and kernel-sequence identity in 2 process(es); nsys kernel names: MANUAL |
| A3 | PASS | plans equal keys in every process; nothing created inside a capture |
| A4 | UNDECIDED | a batch's SM clock drifted by more than 5 percent |
| A5 | PASS | D1: PASS (upper bounds [0.09769630432128906, 0.09400749206542969, 0.09205436706542969]); D2: PASS (upper bounds [0.06244468688964844, 0.0644378662109375, 0.06127357482910156]) |
| A6 | PASS | P1 PASS, D1 PASS, D2 PASS; the incumbent's error is in the JSON (relu reference; elements that carry information are counted) |
| A7 | PASS | graph replay equals eager, nothing created under capture; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace) |
| A8 | PASS | no silent wrong outputs, no errors |
