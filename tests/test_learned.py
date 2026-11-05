import json
import numpy as np
from wafer_review.data import LABELS, ROOT
from wafer_review.composition import orient
from wafer_review.literature import thin
from wafer_review.near_duplicates import search
from wafer_review.verify_learned import verify


def test_equal_density_thinning_preserves_each_donor():
    donors=np.ones((2,52,52),dtype=np.uint8)
    donors[0,15,10:25]=2
    donors[1,14:27,22]=2
    donors[1,0,0]=0
    (random,spatial),_,count=thin(donors,.004,np.random.default_rng(3))
    for im in (random,spatial):
        assert (im==2).sum()==count and im[0,0]==0
        assert ((im==2)&(donors[0]==2)&(donors[1]==1)).any()
        assert ((im==2)&(donors[1]==2)&(donors[0]==1)).any()


def test_near_duplicate_screen_matches_exhaustive_search():
    rng=np.random.default_rng(12)
    train=rng.integers(0,3,(5,52,52),dtype=np.uint8)
    queries=np.stack((orient(train[1],5),orient(train[3],2),train[2]))
    for i,edits in enumerate((8,9,1)):
        pos=rng.choice(2704,edits,replace=False)
        queries[i].flat[pos]=(queries[i].flat[pos]+1)%3
    found=search(train,queries,np.arange(len(train)))
    expected=[]
    for q in queries:
        closest=min((np.count_nonzero(orient(im,t)!=q),i,t) for i,im in enumerate(train) for t in range(8))
        expected.append(closest if closest[0]<=8 else (9,-1,-1))
    np.testing.assert_array_equal(found,expected)


def test_learning_results_against_saved_probabilities():
    assert verify()["model_seed_summaries_checked"]==21


def test_lot_alarm_cutoffs_and_out_of_fold_decisions():
    out=ROOT/"results"
    report=json.loads((out/"alarm_calibration.json").read_text())
    with np.load(out/"alarm_decisions.npz") as a, np.load(out/"composition_predictions.npz") as f, np.load(out/"image_predictions.npz") as c:
        fold=a["fold"];normal=f["external_labels"]=="none"
        ids=np.array([LABELS.index(k) if k!="none" else -1 for k in f["external_labels"]])
        for i in range(5):
            assert not set(f["clusters"][fold==i]) & set(f["clusters"][fold!=i])
        for model,key,z in (("forest","original",f),("cnn","spatial",c)):
            for row in report["models"][model]:
                p=z[f"{row['seed']}_{key}_external"]
                decision=a[f"{model}_{row['seed']}_lot_calibrated"]
                for i,t in enumerate(row["cutoffs"]):
                    calibration=np.sort(p[(fold!=i)&normal].max(1))
                    assert t==calibration[min(len(calibration),int(np.ceil(.9*(len(calibration)+1))))-1]
                    np.testing.assert_array_equal(decision[fold==i],p[fold==i].max(1)>t)
                assert np.isclose(row["lot_calibrated"]["identified"],np.mean((decision&(p.argmax(1)==ids))[~normal]))
