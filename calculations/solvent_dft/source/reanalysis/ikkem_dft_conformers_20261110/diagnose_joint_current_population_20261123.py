"""Full-period torsional quadrature/support diagnostics, never acceptance.

All uniform product-measure points remain in the Boltzmann denominator. An
invalid learned angle gives a conservative probability interval, not removal
of that point followed by renormalization. The physical-only map is sensitivity
analysis, not a replacement for the prospectively evaluated angle model.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
import closed_loop_models_v3_20261123 as models
import score_closed_loop_v3_20261123 as scorer
from harmonic_linker_physical_map_20261123 import HarmonicLinkerPhysicalMap
from torsion_energy_gp_20261120 import predict as energy_predict
from equivariant_angle_residual_20261120 import predict as ordinary_predict
from bounded_equivariant_angle_residual_20261122 import predict as bounded_predict
from diagnose_torsion_population_20261120 import normalized_boltzmann_weights
from coupled_torsion_design_20261118 import distance

HERE=Path(__file__).resolve().parent
POWERS=(12,13,14)
SEEDS=(20261123,20261124)
T=378.15


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def summarize(energies,raw,nearest):
    e=np.asarray(energies,float); b=np.asarray(raw,float); s=np.asarray(nearest,float)
    if e.ndim!=1 or b.shape!=(len(e),3) or s.shape!=e.shape or not all(np.isfinite(x).all() for x in (e,b,s)) or np.any(s<0):
        raise ValueError('Malformed query arrays; no point dropping allowed')
    valid=(b>=0)&(b<=1)
    # Acute angle 46.4--56.4 degrees is the reversed cos-squared interval.
    low,high=np.cos(np.deg2rad([56.4,46.4]))**2
    inside=valid&(b>=low)&(b<=high)
    w=normalized_boltzmann_weights(e,T)
    lower=np.sum(w[:,None]*inside,axis=0)
    invalid_mass=np.sum(w[:,None]*(~valid),axis=0)
    upper=lower+invalid_mass
    return {'n':len(e),'raw_invalid_count':int((~valid).sum()),
        'named_arm0_probability':float(lower[0]) if valid[:,0].all() else None,
        'named_arm0_probability_interval':[float(lower[0]),float(upper[0])],
        'allarm_probability_intervals':np.stack((lower,upper),axis=1).tolist(),
        'invalid_angle_thermal_mass_by_arm':invalid_mass.tolist(),
        'effective_sample_size':float(1/np.sum(w*w)),
        'support':{str(v):{'geometric_fraction_within':float(np.mean(s<=v)),
                             'predicted_thermal_mass_outside':float(w[s>v].sum())}
                   for v in (10.,20.,30.)},
        'negative_energy_well_mass_below_minus_0_2':float(w[e<-.2].sum()),
        'accepted_probability':None,'scientific_acceptance':False}


def numerical_checks(records):
    out={}
    for mode in ('primary','physical_only_sensitivity'):
        for family in ('separable','within','coupled'):
            rows=[r for r in records if r['angle_mode']==mode and r['family']==family]
            tests=[]
            for seed in SEEDS:
                rs=sorted((r for r in rows if r['seed']==seed),key=lambda r:r['power'])
                for a,b in zip(rs,rs[1:]):
                    x,y=a['named_arm0_probability'],b['named_arm0_probability']
                    tests.append({'seed':seed,'powers':[a['power'],b['power']],
                        'eligible':x is not None and y is not None,
                        'passes':x is not None and y is not None and abs(x-y)<=max(.0005,.05*y),
                        'absolute_change':None if x is None or y is None else abs(x-y)})
            last=[r['named_arm0_probability'] for r in rows if r['power']==max(POWERS)]
            width=None if any(x is None for x in last) else max(last)-min(last)
            out[mode+'/'+family]={'doublings':tests,'scramble_width':width,
                'numerical_checks_pass':all(t['passes'] for t in tests) and width is not None and width<=max(.0005,.05*max(last))}
    return out


def forecast(entry,q,base):
    if entry['primary']=='physical_plus_equivariant_residual':
        result=ordinary_predict(entry['residual'],q,base,return_raw=True)
    elif entry['primary']=='physical_plus_bounded_equivariant_residual':
        result=bounded_predict(entry['bounded_residual'],q,base,return_raw=True)
    else: raise ValueError('Unsupported frozen joint angle model')
    return np.asarray(result['raw_cos2'],float)


def run(snapshot,digest,out):
    ctx=models.load_snapshot(snapshot,digest)
    if set(ctx['energy'])!={'NTB','BTB','BBC'}:raise ValueError('Joint snapshot required')
    dest=scorer.direct_child(out,'Diagnostic output',exists=False);dest.mkdir()
    config={'created_utc':datetime.now(timezone.utc).isoformat(),'snapshot':ctx['root'].name,
        'snapshot_manifest_sha256':digest,'powers':list(POWERS),'seeds':list(SEEDS),'temperature_K':T,
        'measure':'uniform product over all listed signed torsions, full360 degrees',
        'primary_event':'namedarm0 central molecular plane/O-C-O plane 51.4+/-5 degrees',
        'branch_scope':'pooled accepted optimization geometries; no start-count statistical weights',
        'scientific_acceptance':False,'accepted_probability':None}
    write(dest/'config.json',config)
    write(dest/'progress.json',{'created_utc':config['created_utc'],'stage':'initializing','completed':[],
                              'scientific_acceptance':False})
    completed=[];all_results={}
    for linker in ('NTB','BTB','BBC'):
        print(json.dumps({'linker':linker,'stage':'physical_calibration'}),flush=True)
        mapper=HarmonicLinkerPhysicalMap(ctx['angles'][linker]['physical'])
        d=models.DIMS[linker];X=np.asarray([r['q'] for r in ctx['rows'] if r['linker']==linker],float)
        records=[]
        for seed in SEEDS:
            Q=(qmc.Sobol(3*d,scramble=True,seed=seed).random_base2(max(POWERS))*360-180).reshape(-1,3,d)
            energy={f:[] for f in ctx['energy'][linker]['models']};raw=[];physical=[]
            for start in range(0,len(Q),256):
                q=Q[start:start+256];b=mapper.predict_cos2(q)
                raw.extend(forecast(ctx['angles'][linker],q,b).tolist());physical.extend(b.tolist())
                for f,m in ctx['energy'][linker]['models'].items():energy[f].extend(energy_predict(m,q).tolist())
            nearest=np.asarray([float(distance(q[None],X).min()) for q in Q])
            arrays={'q':Q,'nearest_training_rms_deg':nearest,'raw_primary':np.asarray(raw),
                    'raw_physical':np.asarray(physical),**{'energy_'+f:np.asarray(e) for f,e in energy.items()}}
            np.savez_compressed(dest/f'{linker.lower()}_seed{seed}.npz',**arrays)
            for power in POWERS:
                n=2**power
                for f in energy:
                    for mode,key in [('primary','raw_primary'),('physical_only_sensitivity','raw_physical')]:
                        records.append({'seed':seed,'power':power,'family':f,'angle_mode':mode,
                            **summarize(arrays['energy_'+f][:n],arrays[key][:n],nearest[:n])})
            completed.append({'linker':linker,'seed':seed})
            write(dest/'progress.json',{'checked_utc':datetime.now(timezone.utc).isoformat(),
                'completed':completed,'scientific_acceptance':False})
            print(json.dumps({'linker':linker,'seed':seed,'stage':'seed_complete'}),flush=True)
        result={'linker':linker,'records':records,'numerical_checks':numerical_checks(records),
                'physical_parity':mapper.parity_report,'scientific_acceptance':False,'accepted_probability':None}
        write(dest/(linker.lower()+'_evaluation.json'),result);all_results[linker]=result
    write(dest/'evaluation.json',{**config,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'results':all_results,'interpretation':'Numerical/support diagnostics only; energy, angle, branch and independent target-DFT acceptance gates remain separate.'})
    sources=scorer.merge_pins(ctx['source_pins'],scorer.base._current_import_closure(),
        {n:models.sha(HERE/n) for n in (Path(__file__).name,'test_diagnose_joint_current_population_20261123.py',
            'fast_linker_physical_map_20261123.py','harmonic_linker_physical_map_20261123.py',
            'test_harmonic_linker_physical_map_20261123.py','closed_loop_models_v3_20261123.py',
            'diagnose_torsion_population_20261120.py','bounded_equivariant_angle_residual_20261122.py')})
    write(dest/'manifest.json',{'payloads':{p.name:models.sha(p) for p in sorted(dest.iterdir()) if p.is_file()},
        'source_pins':sources,'input_pins':ctx['input_pins'],'scientific_acceptance':False,'accepted_probability':None})
    return {'out':dest.name,'manifest_sha256':models.sha(dest/'manifest.json'),'scientific_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--snapshot-sha256',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(run(a.snapshot,a.snapshot_sha256,a.out),indent=2))
