import json
import numpy as np
import pytest
from app import classify, load_model, read_upload
from wafer_review.data import LABELS, ROOT, validate_map
from wafer_review.examples import EXAMPLES, illustrative_map
from wafer_review.model import features, predict_map, template_predictions
from wafer_review.study import accepted_at_quota, impact
from wafer_review.validate import validate


@pytest.mark.parametrize("values", [np.ones((51,52)), np.full((52,52),3), np.zeros((52,52)),
                                   np.full((52,52),np.nan), np.full((52,52),1.5)])
def test_invalid_die_maps(values):
    with pytest.raises(ValueError):
        validate_map(values)


def test_known_die_fraction_and_empty_failure_bins():
    clean=np.ones((52,52),dtype=np.uint8)
    assert not features([clean]).any()
    clean[0,0]=2
    observed=features([clean])[0]
    assert observed.shape==(102,) and observed[0]==1/2704
    assert observed[1]==-1 and observed[2]==-1


def test_component_union_reference_recovers_two_patterns():
    x=np.zeros((9,102))
    y=np.vstack([np.zeros(8),np.eye(8)]).astype(np.uint8)
    for i in range(8):
        x[i+1,38+i]=1
    mixed=(x[2]+x[5])[None,:]
    assert np.array_equal(template_predictions(x,y,mixed)[0],y[2]+y[5])


def test_review_tie_order_and_false_negative_units():
    ids=np.array([5,2,3,1,7])
    keep=accepted_at_quota(np.ones(5),ids,.2)
    assert np.array_equal(ids[~keep],[7])
    truth=np.zeros((5,8),dtype=np.uint8)
    truth[[0,4],0]=1
    row=impact(truth,np.zeros_like(truth),keep)
    assert row["misses_per_1000"]==200 and row["accepted_correct"]==3


@pytest.mark.parametrize("order", ["C","F"])
def test_csv_and_npy_predictions_match(tmp_path,order):
    image=np.array(illustrative_map("Center and scratch"),order=order)
    csv,npy=tmp_path/"map.csv",tmp_path/"map.npy"
    np.savetxt(csv,image,fmt="%d",delimiter=",")
    np.save(npy,image,allow_pickle=False)
    for path in (csv,npy):
        assert np.array_equal(read_upload(path),image)
        assert predict_map(load_model(),read_upload(path))==predict_map(load_model(),image)


def test_reject_pickle_truncated_and_oversize_files(tmp_path):
    p=tmp_path/"bad.npy"
    np.save(p,np.array([dict(a=1)],dtype=object))
    with pytest.raises(ValueError): read_upload(p)
    np.save(p,illustrative_map(EXAMPLES[0]),allow_pickle=False)
    p.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(ValueError): read_upload(p)
    p.write_bytes(b"0"*(128*1024+1))
    with pytest.raises(ValueError): read_upload(p)


def test_demo_inference_and_loaded_scope():
    display,text,table=classify("Edge ring")
    assert display.shape==(260,260,3) and len(table)==8
    assert [r[0] for r in table]==list(LABELS)
    assert "review cutoff" in text and "failing dies" in text
    assert load_model()["dataset_sha256"]==json.loads((ROOT/"protocol/design.json").read_text())["dataset_sha256"]


def test_saved_final_study_and_model():
    assert validate()["model_reload_rows"]==7378


def test_paired_intervals_against_independent_count_resampling():
    metrics=json.loads((ROOT/"results/metrics.json").read_text())
    with np.load(ROOT/"results/predictions.npz",allow_pickle=False) as a:
        truth,pred=a["truth"],a["forest_102"]
        keep={}
        for policy in ("raw","calibrated"):
            order=np.argsort(-a[policy],kind="stable")
            keep[policy]=np.zeros(len(truth),dtype=int)
            keep[policy][order[:len(truth)-round(.2*len(truth))]]=1
    events={"misses_per_1000":((truth==1)&(pred==0)).any(1),
            "residual_per_1000":(truth!=pred).any(1)}
    for key,event in events.items():
        delta=event*(keep["raw"]-keep["calibrated"])
        rng=np.random.default_rng(8820)
        draws=[1000*delta[rng.integers(len(delta),size=len(delta))].sum()/len(delta) for _ in range(2000)]
        np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),metrics["bootstrap"][key]["interval_95"])
        assert np.isclose(1000*delta.mean(),metrics["bootstrap"][key]["estimate"])


def test_normal_and_invalid_examples_do_not_fabricate_labels():
    from wafer_review.model import bits
    assert not bits(np.full((1,8),.5)).any()
    assert bits(np.array([[.51]+[.49]*7])).tolist()==[[1,0,0,0,0,0,0,0]]
    with pytest.raises(ValueError):
        illustrative_map("unknown")
