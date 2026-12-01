from common import *
assert levenshtein("kitten", "sitting") == 3
assert abs(cer("hello world", "hallo world") - 1/11) < 1e-9
assert abs(wer("take two tablets daily", "take two tablet daily") - 0.25) < 1e-9
assert vqa_accuracy("The Red", ["red"]*3 + ["blue"]*7) == 1.0
assert abs(vqa_accuracy("red", ["red", "red"] + ["blue"]*8) - 2/3) < 1e-9
assert vqa_accuracy("green", ["red"]*10) == 0.0
assert looks_like_abstention("Sorry, I can't tell what this is.") and not looks_like_abstention("It is a can of soup.")
assert count_events([0,0.9,0.95,0.2,0,0.8], 0.5, 3) == 2
assert count_events([0.6]*10, 0.5, 4) == 3
lo, hi = wilson_interval(45, 50); assert 0.78 < lo < 0.80 and 0.94 < hi < 0.98, (lo, hi)
s = summarize([100, 200, 300, 400, 500]); assert s["median"] == 300 and s["p95"] == 480, s
# precision / recall example from the chapter (hypothetical numbers)
TP, FP, FN = 120, 20, 30
assert round(TP/(TP+FP), 2) == 0.86 and round(TP/(TP+FN), 2) == 0.80
print("all tests passed")
from common import iou_xyxy, match_detections, prf
assert abs(iou_xyxy((0,0,1,1),(0,0,1,1)) - 1.0) < 1e-9 and iou_xyxy((0,0,1,1),(2,2,3,3)) == 0.0
# 2 GT, 3 preds: one good, one duplicate of same GT (-> FP), one wrong place (-> FP); one GT missed (FN)
gts = [(0,0,.5,.5), (.6,.6,.9,.9)]
preds = [(0.9,(0,0,.5,.5)), (0.8,(0.01,0.01,.5,.5)), (0.7,(.2,.7,.3,.8))]
assert match_detections(preds, gts) == (1, 2, 1), match_detections(preds, gts)
p, r, f2 = prf(120, 20, 30); assert round(p,2)==0.86 and round(r,2)==0.80 and round(f2,3)==0.811, (p,r,f2)
print("detection-matching tests passed")
