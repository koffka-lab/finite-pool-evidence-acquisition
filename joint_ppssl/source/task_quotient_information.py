"""Task-relevant information for paid reliability investigations.

Only the public candidate kernels and permitted correction bank enter the
quotient. Its numerical equivalence is a planning heuristic: all original
hypotheses remain in the statistical confidence and certification calculations.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,time
import numpy as np


@dataclass(frozen=True)
class TaskQuotient:
    class_ids_by_client: tuple
    group_members_by_client: tuple
    production_sources: tuple
    signature_tolerance: float
    menu_sha256: str
    ontology_sha256: str
    signature_sha256_by_client: tuple
    max_within_class_difference_by_client: tuple
    construction_cpu_seconds: float
    construction_wall_seconds: float
    signature_cache_hits: int

    def record(self):
        return {
            'kind':'task_corrected_mean_and_second_trace_quotient',
            'class_ids_by_client':[list(v) for v in self.class_ids_by_client],
            'group_members_by_client':[[list(g) for g in groups] for groups in self.group_members_by_client],
            'production_sources':list(self.production_sources),
            'signature_tolerance':self.signature_tolerance,
            'fingerprint_rule':'round each corrected mean and conditional second squared-norm trace to nearest tolerance bin',
            'menu_sha256':self.menu_sha256,'ontology_sha256':self.ontology_sha256,
            'signature_sha256_by_client':list(self.signature_sha256_by_client),
            'max_within_class_absolute_signature_difference':list(self.max_within_class_difference_by_client),
            'construction_cpu_seconds':self.construction_cpu_seconds,
            'construction_wall_seconds':self.construction_wall_seconds,
            'signature_cache_hits':self.signature_cache_hits,
            'scope':'planning only; does not merge likelihoods, confidence hypotheses or robust certificate vertices',
        }


def build_task_quotient(menu,C,bank,production_sources=None,signature_tolerance=1e-10):
    """Group hypotheses indistinguishable by permitted task moments.

    For every permitted source and retained correction D, the fingerprint has
    D Q_h and sum_u ||D(:,u)||² Q_h(u,:). Identical clients are reused only when
    their entire public kernels and correction arrays have identical bytes.
    """
    cpu0,wall0=time.process_time(),time.perf_counter()
    C=np.asarray(C,float);tol=float(signature_tolerance)
    if not np.isfinite(tol) or tol<=0:raise ValueError('Positive finite signature tolerance required')
    sources=tuple(range(menu.n_sources)) if production_sources is None else tuple(sorted(set(int(a) for a in production_sources)))
    if not sources or any(a<0 or a>=menu.n_sources for a in sources):raise ValueError('Nonempty valid production-source subset required')
    ids_out=[];members_out=[];digests=[];max_diff=[];cache={};hits=0
    for i in range(menu.n_clients):
        corrections={a:[np.asarray(c.Z,float) for c in bank[i][a] if c is not None] for a in sources}
        key=hashlib.sha256()
        for a in sources:
            key.update(str(a).encode())
            for D in corrections[a]:
                key.update(np.asarray(D.shape,np.int64).tobytes());key.update(D.tobytes())
            for h in range(menu.n_hypotheses):key.update(np.asarray(menu.kernels[i][h][a],float).tobytes())
        key=key.hexdigest()
        if key in cache:
            ids,members,digest,maximum=cache[key];hits+=1
        else:
            signature=[]
            for h in range(menu.n_hypotheses):
                parts=[]
                for a in sources:
                    Q=np.asarray(menu.kernels[i][h][a],float)
                    for D in corrections[a]:
                        parts.extend([(D@Q).ravel(),np.sum(D*D,axis=0)@Q])
                signature.append(np.concatenate(parts) if parts else np.empty(0))
            signature=np.asarray(signature)
            if not np.isfinite(signature).all():raise ValueError('Nonfinite public moment signature')
            scaled=signature/tol
            if np.max(abs(scaled),initial=0)>np.iinfo(np.int64).max/2:raise ValueError('Signature tolerance is too small for safe integer fingerprinting')
            quantized=np.rint(scaled).astype(np.int64);mapping={};ids=[];groups=[]
            for h,row in enumerate(quantized):
                fingerprint=row.tobytes()
                if fingerprint not in mapping:mapping[fingerprint]=len(groups);groups.append([])
                group=mapping[fingerprint];ids.append(group);groups[group].append(h)
            maximum=0.
            for group in groups:
                if len(group)>1 and signature.shape[1]:
                    maximum=max(maximum,float(np.max(np.ptp(signature[group],axis=0))))
            if maximum>tol*(1+1e-6):raise ArithmeticError('Within-bin signature difference exceeds recorded tolerance')
            ids=tuple(ids);members=tuple(tuple(g) for g in groups)
            digest=hashlib.sha256(quantized.tobytes()).hexdigest()
            cache[key]=ids,members,digest,maximum
        ids_out.append(ids);members_out.append(members);digests.append(digest);max_diff.append(maximum)
    return TaskQuotient(tuple(ids_out),tuple(members_out),sources,tol,str(menu.sha256),
        hashlib.sha256(C.tobytes()).hexdigest(),tuple(digests),tuple(max_diff),
        time.process_time()-cpu0,time.perf_counter()-wall0,hits)


def quotient_information(menu,posterior,i,a,label,quotient):
    """I(task-equivalence class; fresh source outcome | known label/history).

    The group-marginal joint law is formed from the ORIGINAL full posterior.
    Nothing is written back to posterior, likelihood or confidence state.
    """
    if str(menu.sha256)!=quotient.menu_sha256:raise ValueError('Quotient belongs to another public menu')
    p=np.asarray(posterior,float)
    if p.shape!=(menu.n_hypotheses,) or not np.isfinite(p).all() or np.any(p<0) or p.sum()<=0:raise ValueError('Invalid planning posterior')
    p=p/p.sum();ids=np.asarray(quotient.class_ids_by_client[int(i)],int)
    Q=np.stack([menu.kernels[int(i)][h][int(a)][:,int(label)] for h in range(menu.n_hypotheses)])
    joint=np.zeros((int(ids.max())+1,Q.shape[1]));np.add.at(joint,ids,p[:,None]*Q)
    groups=joint.sum(1);outcome=joint.sum(0);denominator=groups[:,None]*outcome[None,:]
    positive=joint>0
    info=float(np.sum(joint[positive]*np.log(joint[positive]/denominator[positive])))
    return max(0.,info)
