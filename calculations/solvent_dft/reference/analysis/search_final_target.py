"""Search final solvent-DFT fitted surfaces at the common plane angle.

Read-only against existing calculations/models. A fitted-surface minimum is
kept separate from a directly optimized DFT target, and never called global.
All torsions on all three arms are variables; no CO2H torsion is zeroed.
"""
from pathlib import Path
import sys, json, hashlib, argparse, time, os
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CALC = Path(os.environ.get('HF_MOL_CALC_ROOT') or HERE.parents[2] / 'reanalysis/ikkem_dft_conformers_20261110')
sys.path.insert(0, str(CALC))
import closed_loop_models_v4_20261127 as models
import coupled_target_minimizer_20261121 as cm
from harmonic_linker_physical_map_20261123 import HarmonicLinkerPhysicalMap
from equivariant_angle_residual_20261120 import predict as residual_predict
from ntb_ring_candidate_v1_20261126 import ring_map
from angular_orientation_residual_v1_20261129 import predict as orientation_predict
import diagnose_btc_target_minimum_20261123 as btc_base
from diagnose_joint_current_population_20261123 import forecast as angle_forecast

JOINT = 'refit_r47_complete_recheck_20261129_user01'
BTC = 'btc137_refit_b19_20261125_0400'
ANGLE = 'ntb_orientation_fix_tuned_20261129/NTB460_candidate.json'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def load(name):
    p=CALC/name
    return models.load_snapshot(p,sha(p/'snapshot_manifest.json'))

def functions(ctx,l):
    entry=ctx['energy'][l];family=entry['selected_family'];em=entry['models'][family]
    ef=lambda q:np.asarray(models.predict_energy(em,np.asarray(q,float)),float)
    if l=='BTC':
        fs,adapter=btc_base._model_functions(ctx)
        af=fs['raw_cos2']
    else:
        ae=ctx['angles'][l];physical=HarmonicLinkerPhysicalMap(ae['physical'])
        if l=='NTB':
            candidate=json.loads((CALC/ANGLE).read_text(encoding='utf8'))
            af=lambda q:orientation_predict(candidate,ring_map(np.asarray(q,float)),
                         physical.predict_cos2(np.asarray(q,float)),return_raw=True)['raw_cos2']
        else:
            af=lambda q:angle_forecast(ae,np.asarray(q,float),
                          physical.predict_cos2(np.asarray(q,float)))
    return ef,af,family

def run_linker(ctx,l,out):
    start=time.time(); ef,af,family=functions(ctx,l)
    rows=[r for r in ctx['rows'] if r['linker']==l]
    d=models.DIMS[l]; chosen=[]; seen=set()
    def add(q):
        q=(np.asarray(q,float)+180)%360-180;key=tuple(np.round(q.ravel(),6))
        if key not in seen:seen.add(key);chosen.append(q)
    for r in sorted(rows,key=lambda r:r['energy_kcal_mol'])[:6]:add(r['q'])
    for r in sorted(rows,key=lambda r:abs(r.get('plane_deg',90)-51.4))[:6]:add(r['q'])
    # Include all exact-plane DFT target starts when available; these have not
    # necessarily entered the all-arm fitting data.
    if l=='BTC':
        for q in btc_base._archived_target_starts()[0]:add(q)
    else:
        p=CALC/'joint342_target_minimum_diagnostic_20261125_0740/evaluation.json'
        if l in ['BTB','BBC']:
            old=json.loads(p.read_text(encoding='utf8'))['results'][l]
            for record in old['by_seed'].values():
                best=record['families'][family].get('best')
                if best:add(best['q'])
    for seed in [20261129,20261130]:
        for q in qmc.Sobol(3*d,scramble=True,seed=seed).random_base2(2).reshape(-1,3,d)*360-180:add(q)
    starts=np.asarray(chosen)
    # Directly evaluate API consistency at the observed references.
    assert np.isfinite(ef(starts)).all() and np.isfinite(af(starts)).all()
    write(out/f'{l}_progress.json',{'stage':'searching','starts':len(starts),'family':family})
    result=cm.minimize_target(ef,af,starts,target_deg=51.4,arm=0,maxiter=200,tolerance_cos2=1e-6)
    free=[]
    for q in starts[:6]:
        opt=minimize(lambda x:float(ef(x.reshape(1,3,d))[0]),q.ravel(),method='L-BFGS-B',
                     bounds=[(-180,180)]*(3*d),options={'maxiter':200,'ftol':1e-11})
        if opt.success:free.append({'energy':float(opt.fun),'q':opt.x.reshape(3,d).tolist()})
    baseline=min([r['energy_kcal_mol'] for r in rows]+[x['energy'] for x in free])
    best=result['best']
    payload={'linker':l,'snapshot':ctx['root'].name,'snapshot_sha256':sha(ctx['root']/'snapshot_manifest.json'),
             'selected_family':family,'training_observations':len(rows),'target_deg':51.4,
             'target_arm_zero_based':0,'starts':starts.tolist(),'search':result,
             'unconstrained_searches':free,'fitted_reference_minimum':baseline,
             'best_target_cost_relative_to_fitted_minimum':None if best is None else best['energy']-baseline,
             'lowest_observed_DFT_reference':min(r['energy_kcal_mol'] for r in rows),
             'all_coordinates_variable':True,'carboxylate_angles_fixed_zero':False,
             'interpretation':'Lowest feasible fitted-surface result found; not direct DFT energy or a certified global minimum.',
             'seconds':time.time()-start}
    if l=='NTB':payload['angle_model_sha256']=sha(CALC/ANGLE)
    write(out/f'{l}_target.json',payload)
    print(json.dumps({k:payload[k] for k in ['linker','selected_family','training_observations',
                      'best_target_cost_relative_to_fitted_minimum','seconds']}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--linker',action='append');p.add_argument('--out',default='target_search');a=p.parse_args()
    out=HERE/a.out;out.mkdir(exist_ok=True)
    j=load(JOINT);b=load(BTC)
    with threadpool_limits(1):
        for l in a.linker or ['BTC','NTB','BTB','BBC']:
            assert not (out/f'{l}_target.json').exists(),'Do not duplicate completed searches'
            run_linker(b if l=='BTC' else j,l,out)

if __name__=='__main__':main()
