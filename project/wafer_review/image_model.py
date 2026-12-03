import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .composition import SEEDS
from .data import ROOT, load_study
from .followup import transfer_data
from .literature import compare, summary


class WaferCNN(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        self.encoder = nn.Sequential(
            nn.Conv2d(2,12,5,padding=2,bias=False), nn.BatchNorm2d(12), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(12,24,3,padding=1,bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(24,32,3,padding=1,bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(320,64),nn.ReLU(),nn.Linear(64,8))

    def forward(self, maps):
        local = self.encoder(maps)
        grid = F.adaptive_avg_pool2d(local,3) if self.spatial else local.mean((2,3),keepdim=True).expand(-1,-1,3,3)
        return self.head(torch.cat((grid.flatten(1),local.amax((2,3))),dim=1))


def inputs(maps):
    batches = []
    for offset in range(0,len(maps),512):
        values = maps[offset:offset+512]
        channels = np.stack((values>0, values==2),axis=1).astype(np.float32)
        batches.append(F.avg_pool2d(torch.from_numpy(channels),2))
    return torch.cat(batches)


def fit_predict(train, target, test, seed, spatial):
    torch.manual_seed(seed)
    model = WaferCNN(spatial)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    order_rng = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(10):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(train),generator=order_rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train[indices])
            loss = F.binary_cross_entropy_with_logits(logits,target[indices])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        losses.append(total/len(train))
    model.eval()
    if seed==SEEDS[0]:
        kind="spatial" if spatial else "pooled"
        np.savez_compressed(ROOT/f"model/cnn_{kind}_{seed}.npz",
                            **{key:value.detach().cpu().numpy() for key,value in model.state_dict().items()})
    with torch.inference_mode():
        scores = np.concatenate([model(x).sigmoid().numpy() for x in test.split(256)])
    return scores, losses, sum(p.numel() for p in model.parameters())


def run():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    out = ROOT/"results"
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as archive:
        ref = dict(archive)
    maps, y, split, _ = load_study()
    train, assess = ref["train"],ref["assessment"]
    assert not set(np.r_[train,assess]) & set(split["test"])
    assert (y[train].sum(1)<=3).all()
    ext, names, ids, clusters, _ = transfer_data(maps[train])
    for k, vals in (("external_ids",ids),("external_labels",names),("clusters",clusters),("truth",y[assess])):
        np.testing.assert_array_equal(ref[k],vals)
    train_x = inputs(maps[train])
    train_y = torch.from_numpy(y[train].astype(np.float32))
    test_x = inputs(np.concatenate((maps[assess],ext)))
    report = dict(protocol="protocol/IMAGE_MODEL.md", runs={}, seeds=list(SEEDS), epochs=10,device="cpu",
                  torch=torch.__version__,training_maps=len(train),development_maps=len(assess),external_maps=len(ext))
    results = {}
    for seed in SEEDS:
        runs = {}
        for key,spatial in (("pooled",False),("spatial",True)):
            p,losses,count = fit_predict(train_x,train_y,test_x,seed,spatial)
            dev,ext_p = p[:len(assess)],p[len(assess):]
            results[f"{seed}_{key}_development"] = dev
            results[f"{seed}_{key}_external"] = ext_p
            runs[key] = dict(**summary(dev,ext_p,ref),training_loss=losses,parameter_count=count)
        assert runs["pooled"]["parameter_count"]==runs["spatial"]["parameter_count"]
        for cohort in ("development","external"):
            key=f"{seed}_original_{cohort}"
            results[key]=ref[key]
        runs["original"] = summary(results[f"{seed}_original_development"],results[f"{seed}_original_external"],ref)
        report["runs"][str(seed)] = runs
    report["contrasts"]={"spatial_minus_forest":compare(ref,results,"spatial","original"),
                         "spatial_minus_pooled":compare(ref,results,"spatial","pooled")}
    np.savez_compressed(out/"image_predictions.npz",**{k:v for k,v in results.items() if "_original_" not in k})
    (out/"image_model.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    run()
