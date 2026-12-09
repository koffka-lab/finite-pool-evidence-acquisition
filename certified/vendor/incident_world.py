"""Controlled incident worlds for the KAIS manuscript's structural panel.

This is the known-kernel mechanism panel from Section11.5, not the paid
calibration or field-telemetry experiment. Public features and graph metadata
are identical in a paired label-permutation world. The family and targeted1
channels cannot distinguish the exchanged fine labels. Hidden labels are
confined to the provider/evaluator; acquisition policies receive PublicPool.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import time
import numpy as np


SOURCE_NAMES = ('gold', 'family', 'targeted1', 'targeted2', 'deep')
BASE_PRICES = np.array([40., 1., 4., 12., 24.])
K_FINE = 12
COARSE = np.zeros((4, 12))
COARSE[np.arange(12)//3, np.arange(12)] = 1.
LABEL_SWAP = np.arange(12)
for _family in range(4):
    LABEL_SWAP[3*_family+1], LABEL_SWAP[3*_family+2] = 3*_family+2, 3*_family+1


def readonly(a):
    out = np.asarray(a).copy(); out.setflags(write=False); return out


def kernels(noise, abstention):
    """Five known stochastic channels; the last weak row is abstention."""
    if not 0 <= noise < 1 or not 0 <= abstention < 1:
        raise ValueError('Invalid known noise/abstention level')
    labels = np.arange(12); family = labels//3; within = labels%3
    codes = (family, 2*family+(within==0), 2*family+(within==1), labels)
    output = [np.eye(12)]
    for code, outcomes in zip(codes, (4,8,8,12)):
        q = np.full((outcomes+1,12), (1-abstention)*noise/(outcomes-1))
        q[code,labels]=(1-abstention)*(1-noise)
        q[-1]=abstention
        if not np.allclose(q.sum(0),1.):raise AssertionError('Invalid channel')
        output.append(q)
    return tuple(readonly(q) for q in output)


@dataclass(frozen=True)
class PublicPool:
    features: np.ndarray
    graph_edges: np.ndarray
    service_names: tuple[str,...]
    record_missing_probability: float
    record_age_scale: float
    client_weight: float
    source_prices: np.ndarray
    known_channels: tuple[np.ndarray,...]


class IncidentWorld:
    """Backend plus evaluator; terminal controller is given only public_train."""
    def __init__(self, seed, *, n_clients=8, n_train=1024, n_test=512,
                 dimension=32, paired_swap=False):
        if (n_clients,n_train,n_test,dimension)!=(8,1024,512,32):
            raise ValueError('The structural development uses the manuscript primary dimensions')
        setup_cpu, setup_wall=time.process_time(),time.perf_counter()
        self.seed=int(seed);self.paired_swap=bool(paired_swap)
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),401]))
        centers=rng.normal(size=(12,dimension-1))
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        self._train_labels=[];self._test_labels=[];self.public_train=[];self.public_test=[]
        self.ledger=[]
        for client in range(n_clients):
            prevalence=rng.dirichlet(np.full(12,.3))
            counts=np.full(12,4)+rng.multinomial(n_train-48,prevalence)
            train_y=np.repeat(np.arange(12),counts);rng.shuffle(train_y)
            test_y=rng.choice(12,n_test,p=prevalence)
            noise=float(rng.uniform(.02,.15)); abstain=float(rng.uniform(.01,.08))
            q=kernels(noise,abstain)
            multiplier=float(rng.uniform(.5,2.))
            edges=np.array([(j,j+1) for j in range(19)]+
                [(j,k) for j in range(20) for k in range(j+2,20) if rng.random()<.08],int)
            names=tuple('svc_'+hashlib.sha256(f'{seed}/{client}/{j}'.encode()).hexdigest()[:10]
                        for j in range(20))
            missing=float(rng.uniform(0,.4));age=float(rng.uniform(1,20))
            for y, destination in ((train_y,self.public_train),(test_y,self.public_test)):
                feature=np.column_stack((np.ones(len(y)), centers[y]+rng.normal(0,.12,size=(len(y),dimension-1))))
                feature/=np.maximum(np.linalg.norm(feature,axis=1,keepdims=True),1.)
                if np.max(np.linalg.norm(feature,axis=1))>1+1e-12:raise AssertionError('Feature bound failed')
                destination.append(PublicPool(readonly(feature),readonly(edges),names,
                    missing,age,1/n_clients,readonly(BASE_PRICES*multiplier),q))
            self._train_labels.append(readonly(LABEL_SWAP[train_y] if paired_swap else train_y))
            self._test_labels.append(readonly(LABEL_SWAP[test_y] if paired_swap else test_y))
        self.preparation_cpu_seconds=time.process_time()-setup_cpu
        self.preparation_wall_seconds=time.perf_counter()-setup_wall

    def query(self, client, ids, source, *, repeat=0, diagnostic=False):
        """Fresh tool outcomes from a frozen source, with auditable provenance.

        The known-kernel panel rejects gold purchases. Each (case,source,repeat)
        has a shared potential uniform for paired-world comparison. Calling it
        again with the same repeat returns the same evidence, not a new draw.
        """
        if source==0:raise ValueError('Fine-label purchases are excluded from the structural panel')
        started_cpu,started_wall=time.process_time(),time.perf_counter()
        ids=np.asarray(ids,int)
        if ids.ndim!=1 or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=1024):
            raise ValueError('One distinct in-pool case per source draw is required')
        pool=self.public_train[client];q=pool.known_channels[source]
        # Independent streams per client/source/repeat, and identical across
        # the paired structural worlds. The controller cannot access labels.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,client,source,int(repeat),402]))
        uniforms=rng.random(1024)[ids]
        y=self._train_labels[client][ids]
        cumulative=np.cumsum(q[:,y],axis=0)
        outcomes=np.minimum((uniforms[None,:]>cumulative).sum(0),len(q)-1)
        labels=[f'protocol:{SOURCE_NAMES[source]}/outcome:{int(u)}' for u in outcomes]
        records=[{'case':int(j),'source':SOURCE_NAMES[source],
            'node':pool.service_names[int(j)%20],'record':label,'repeat':int(repeat)}
            for j,label in zip(ids,labels)]
        payload=json.dumps(records,separators=(',',':')).encode()
        event={'client':int(client),'source':SOURCE_NAMES[source],'source_index':int(source),
            'ids':ids.tolist(),'repeat':int(repeat),'outcomes':outcomes.tolist(),
            'price_units':float(len(ids)*pool.source_prices[source]),
            'payload_bytes':len(payload),'cpu_seconds':time.process_time()-started_cpu,
            'wall_seconds':time.perf_counter()-started_wall,'diagnostic':bool(diagnostic),
            'ground_truth_requested':False,'known_kernel_supplied':True,
            'freshness_key':'world/client/case/source/repeat'}
        self.ledger.append(event)
        return outcomes.copy()

    def evaluator_labels(self, split='train'):
        """Evaluation-only route; never pass this object to the controller."""
        values=self._train_labels if split=='train' else self._test_labels
        return tuple(y.copy() for y in values)

    def public_hash(self):
        h=hashlib.sha256()
        for pool in (*self.public_train,*self.public_test):
            for a in (pool.features,pool.graph_edges,pool.source_prices):h.update(a.tobytes())
            h.update(json.dumps(pool.service_names).encode())
            for q in pool.known_channels:h.update(q.tobytes())
        return h.hexdigest()


def softmax(W,X):
    z=X@np.asarray(W).T;z-=z.max(axis=1,keepdims=True)
    p=np.exp(z);return p/p.sum(axis=1,keepdims=True)


def exact_gradient(world,W,C,split='train'):
    """Evaluator-only full-label gradient of Eq3, with fixed client weights."""
    pools=world.public_train if split=='train' else world.public_test
    labels=world.evaluator_labels(split)
    return sum(pool.client_weight*((softmax(W,pool.features)-C[:,y].T).T@pool.features)/len(y)
               for pool,y in zip(pools,labels))


def exact_loss(world,W,C,split='test'):
    pools=world.public_train if split=='train' else world.public_test
    labels=world.evaluator_labels(split);loss=0.
    for pool,y in zip(pools,labels):
        z=pool.features@W.T;maximum=z.max(axis=1)
        lse=maximum+np.log(np.exp(z-maximum[:,None]).sum(1))
        loss+=pool.client_weight*float(np.mean(lse-np.sum(C[:,y].T*z,axis=1)))
    return loss
