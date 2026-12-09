"""Fixed-feature federated softmax evaluation, shared by every acquisition rule.

Public training features determine H(W). Acquisition supplies only an estimate
of the fixed label moment M. Evaluation labels never enter the optimizer.
Communication is the serialized float64 sufficient-statistic payload, not a
claim about a live network deployment. Clients are simulated in one process.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import time
import numpy as np


@dataclass(frozen=True)
class FederatedFeatures:
    train: tuple[np.ndarray, ...]
    test: tuple[np.ndarray, ...]
    weights: np.ndarray

    def __post_init__(self):
        if len(self.train) != len(self.test) or len(self.train) != len(self.weights):
            raise ValueError('Client dimensions disagree')
        if not np.isclose(np.sum(self.weights), 1.) or np.min(self.weights) <= 0:
            raise ValueError('Original client weights must be positive and sum to one')
        if any(np.max(np.linalg.norm(x, axis=1)) > 1.+1e-10 for x in self.train+self.test):
            raise ValueError('Feature norm bound exceeded')


def label_moment(features, labels, C, weights):
    """Evaluator or explicitly purchased census only; not a policy shortcut."""
    return sum(p*(C[:, y]@x)/len(y) for p,x,y in zip(weights,features,labels))


def probabilities(W, X):
    z=X@W.T
    z-=z.max(axis=1,keepdims=True)
    e=np.exp(z)
    return e/e.sum(axis=1,keepdims=True)


def evaluate(W, Xs, ys, C, weights):
    r=C.shape[0]
    confusion=np.zeros((r,r))
    loss=brier=ece=0.
    per_client=[]
    for p,x,y in zip(weights,Xs,ys):
        target=np.argmax(C[:,y],axis=0)
        z=x@W.T
        mx=z.max(axis=1)
        logden=mx+np.log(np.exp(z-mx[:,None]).sum(axis=1))
        pr=probabilities(W,x)
        pred=pr.argmax(axis=1)
        ce=float(np.mean(logden-z[np.arange(len(y)),target]))
        br=float(np.mean(np.sum((pr-C[:,y].T)**2,axis=1)))
        conf=pr.max(axis=1)
        # Ten bins fixed before any run, last includes probability one.
        binid=np.minimum((conf*10).astype(int),9)
        local_ece=0.
        for b in range(10):
            take=binid==b
            if take.any():
                local_ece+=float(np.mean(take))*abs(float(np.mean(pred[take]==target[take]))-float(np.mean(conf[take])))
        counts=np.zeros((r,r))
        np.add.at(counts,(target,pred),1)
        confusion+=p*counts/len(y)
        loss+=p*ce;brier+=p*br;ece+=p*local_ece
        per_client.append({'cross_entropy':ce,'accuracy':float(np.mean(pred==target)),
                           'brier':br,'ece_10_bins':local_ece,'n':len(y)})
    recall=np.divide(np.diag(confusion),confusion.sum(1),out=np.zeros(r),where=confusion.sum(1)>0)
    precision=np.divide(np.diag(confusion),confusion.sum(0),out=np.zeros(r),where=confusion.sum(0)>0)
    f1=np.divide(2*recall*precision,recall+precision,out=np.zeros(r),where=recall+precision>0)
    return {'cross_entropy':float(loss),'accuracy':float(np.trace(confusion)),
            'macro_recall':float(np.mean(recall)),'macro_f1':float(np.mean(f1)),
            'class_recall':recall.tolist(),'class_f1':f1.tolist(),
            'brier':float(brier),'ece_10_bins':float(ece),'per_client':per_client,
            'weighted_confusion':confusion.tolist()}


def train_fixed_moment(public: FederatedFeatures, Mhat, *, rounds=75, step=2.,
                       moment_schedule=None, initial_W=None):
    """Run common exact H minus acquired M; no hidden labels accepted here."""
    cpu=time.process_time();wall=time.perf_counter()
    r,d=np.asarray(Mhat).shape
    W=np.zeros((r,d)) if initial_W is None else np.asarray(initial_W).copy()
    X=np.concatenate(public.train)
    case_weights=np.concatenate([np.full(len(x),p/len(x)) for p,x in zip(public.weights,public.train)])
    checkpoints={0:W.copy()}
    for t in range(1,rounds+1):
        active=np.asarray(moment_schedule[t-1]) if moment_schedule is not None else Mhat
        H=(probabilities(W,X)*case_weights[:,None]).T@X
        W-=step*(H-active)
        if not np.all(np.isfinite(W)):
            raise FloatingPointError('Nonfinite common predictor')
        if t in (1,5,10,24,25,49,50,75) or t==rounds:
            checkpoints[t]=W.copy()
    elapsed={'training_cpu_seconds':time.process_time()-cpu,
             'training_wall_seconds':time.perf_counter()-wall,
             'rounds':int(rounds),'step_size':float(step),
             'communication_bytes':int(rounds*(len(public.train)+1)*r*d*8+len(public.train)*r*d*8),
             'communication_model':'float64 client gradients, broadcast W, and one client moment per run; simulated, no transport headers'}
    return W,checkpoints,elapsed


def feature_digest(public):
    h=hashlib.sha256()
    for x in public.train+public.test:h.update(np.asarray(x,dtype=np.float64).tobytes())
    h.update(np.asarray(public.weights,dtype=np.float64).tobytes())
    return h.hexdigest()
