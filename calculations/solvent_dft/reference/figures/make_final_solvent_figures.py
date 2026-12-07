"""Final solvent-only comparison figures from audited saved calculations.

The fitted target, direct DFT target, and finite-band integral have explicitly
different labels. No gas-phase or AIMNet2 energy is plotted.
"""
from pathlib import Path
import json, csv, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent; ANA=ROOT/'analysis'
OLD=ROOT.parent/'solvent_results_si_20261118_v6'
if not OLD.exists():OLD=ROOT/'data'
ORDER=['BTC','NTB','BTB','BBC']
C={'BTC':'#6e7477','NTB':'#15989b','BTB':'#f16a36','BBC':'#244e6b'}
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
    'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'axes.linewidth':.65,'lines.linewidth':1,'svg.fonttype':'none',
    'pdf.fonttype':42,'ps.fonttype':42,'legend.fontsize':7,'savefig.facecolor':'white'})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
POP=read(ANA/'final_population_summary.json')
canonical=ROOT.parent/'revision_new_data_20261129/calculation_evidence/canonical_787_observations.json'
if not canonical.exists():canonical=ROOT/'data/canonical_787_observations.json'
CAN=read(canonical)
if isinstance(CAN,dict):CAN=CAN.get('observations',CAN.get('rows'))
with (OLD/'solvent_target_summary.csv').open(encoding='utf-8-sig',newline='') as f:
    DIRECT=list(csv.DictReader(f))

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2.5,width=.65,pad=2)
    ax.set_facecolor('white')
def save(fig,name):
    for ext in ['svg','pdf','png']:
        fig.savefig(HERE/f'{name}.{ext}',dpi=500)
    plt.close(fig)
def load_targets():
    # Direct values are from the accepted, eight-start solvent optimizations.
    out=[]
    for l in ORDER:
        r=read(ANA/f'target_search/{l}_target.json')
        dr=next(x for x in DIRECT if x.get('linker','').upper()==l)
        # Preserve the source schema in the exported comparison.
        direct=float(dr['electronic_penalty_kcal_mol'])
        out.append({'linker':l,'fitted_target_cost_kcal_mol':r['best_target_cost_relative_to_fitted_minimum'],
                    'direct_DFT_target_cost_kcal_mol':direct,'fitted_starts':len(r['starts']),
                    'fitted_feasible':r['search']['n_feasible'],
                    'fitted_source':f'analysis/target_search/{l}_target.json',
                    'direct_source':'solvent_results_si_20261118_v6/solvent_target_summary.csv'})
    return out
TARGET=load_targets()

def costs(ax,letter=None):
    for i,r in enumerate(TARGET):
        l=r['linker'];v=r['fitted_target_cost_kcal_mol'];d=r['direct_DFT_target_cost_kcal_mol']
        ax.vlines(i,0,v,color=C[l],lw=2)
        ax.plot(i,v,'o',color=C[l],ms=5)
        ax.plot(i+.12,d,'D',mfc='white',mec=C[l],ms=4,mew=1)
        ax.text(i-.03,v+.17,f'{v:.2f}',ha='center',va='bottom',fontsize=7.5)
    ax.set(xticks=range(4),xticklabels=ORDER,ylim=(0,4.05),xlim=(-.55,3.65),
           ylabel=r'Energy cost (kcal mol$^{-1}$)')
    ax.set_title('51.4° target orientation',loc='left',pad=8)
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='none',color='#444',label='Fitted minimum'),
                       Line2D([],[],marker='D',mfc='white',mec='#444',linestyle='none',label='Direct solvent DFT')],
              frameon=False,loc='upper right',handletextpad=.4,borderaxespad=0)
    clean(ax)
    if letter:ax.text(-.19,1.13,letter,transform=ax.transAxes,weight='bold',fontsize=10)

def populations(ax,sensitivity=1,compact=False):
    for i,l in enumerate(ORDER):
        a=POP['aggregate'][l];lo=100*a['arm0_lower_seed_range'][0]
        hi=100*a['arm0_upper_with_invalid_mass_range'][1]
        v=(lo+hi)/2
        s=a['sensitivity_envelope'][str(sensitivity)]
        slo=100*s['arm0_eroded_lower_range'][0];shi=100*s['arm0_dilated_upper_range'][1]
        ax.vlines(i,slo,shi,color=C[l],lw=1.1,alpha=.55)
        ax.hlines([slo,shi],i-.08,i+.08,color=C[l],lw=.8,alpha=.65)
        ax.vlines(i,lo,hi,color=C[l],lw=4)
        ax.plot(i,v,'o',color=C[l],ms=5)
        label=(f'{lo:.1f}–{hi:.1f}' if l=='BTB' else f"{100*a['arm0_lower_mean']:.2f}")
        ax.text(i,shi+.8,label,ha='center',va='bottom',fontsize=7.5)
    ax.set(xticks=range(4),xticklabels=ORDER,ylim=(0,25 if sensitivity==2 else 22.5),
           xlim=(-.55,3.55),ylabel='Target-band probability (%)')
    ax.set_title('51.4 ± 5° at 105 °C',loc='left',pad=8)
    clean(ax)

def strip():
    fig,axs=plt.subplots(1,2,figsize=(182.4/25.4,46/25.4))
    fig.subplots_adjust(left=.095,right=.98,bottom=.23,top=.78,wspace=.55)
    costs(axs[0]);populations(axs[1],1,True)
    fig.text(.07,.94,'e',weight='bold',fontsize=10,ha='left',va='top')
    save(fig,'Figure1e_solvent_comparison')

def observations():
    fig=plt.figure(figsize=(180/25.4,119/25.4))
    gs=fig.add_gridspec(2,4,left=.075,right=.98,bottom=.14,top=.91,hspace=.63,wspace=.45)
    for i,l in enumerate(ORDER):
        ax=fig.add_subplot(gs[0,i]);rows=[r for r in CAN if r['linker']==l]
        x=[r['actual_arm_angles_deg'][0] for r in rows];y=[r['energy_kcal_mol'] for r in rows]
        ax.scatter(x,y,s=8,c=C[l],alpha=.48,edgecolors='none',rasterized=False)
        ax.axvline(51.4,color='#555',lw=.7,ls=(0,(3,2)))
        ax.set(xlim=(0,90),xticks=[0,45,90],title=l,xlabel=r'$\theta$ (°)')
        if i==0:ax.set_ylabel(r'DFT energy (kcal mol$^{-1}$)')
        ax.text(.03,.95,f'n = {len(rows)}',transform=ax.transAxes,va='top',fontsize=7)
        clean(ax)
    ax=fig.add_subplot(gs[1,:2]);costs(ax,'b')
    ax2=fig.add_subplot(gs[1,2:]);ax2.axis('off')
    ax2.text(0,.95,'Solvent-inclusive calculations',fontsize=9,weight='bold',va='top')
    ax2.text(0,.76,'ωB97X-D/def2-SVP · SMD(DMF)\n\nAll selected arm torsions sampled together.\nTerminal aryl–C(O) rotations included.\n\nFilled circles: constrained fitted-surface search.\nOpen diamonds: exact-plane DFT optimization.',
             fontsize=8,va='top',linespacing=1.5)
    fig.text(.015,.975,'a',weight='bold',fontsize=10,va='top')
    save(fig,'Solvent_DFT_targets')

def densities():
    with (ANA/'final_angle_histograms.csv').open(encoding='utf8',newline='') as f:h=list(csv.DictReader(f))
    fig=plt.figure(figsize=(180/25.4,118/25.4))
    gs=fig.add_gridspec(2,3,left=.085,right=.98,bottom=.13,top=.86,width_ratios=[1,1,1.26],
                        hspace=.60,wspace=.50)
    for i,l in enumerate(ORDER):
        ax=fig.add_subplot(gs[i//2,i%2]);rows=[r for r in h if r['linker']==l]
        a=np.array([[float(r['weighted_mass']) for r in rows if r['seed']==seed] for seed in ['20261123','20261124']])
        edges=np.arange(0,92,2);density=a.mean(axis=0)*50
        ax.axvspan(46.4,56.4,facecolor='#E4D3AD',alpha=.55,edgecolor='none',zorder=0)
        ax.stairs(density,edges,color=C[l],lw=1.2)
        ax.set(xlim=(0,90),xticks=[0,30,60,90],title=l,xlabel='Plane angle θ (°)',ylabel='Probability (% per °)')
        clean(ax)
    ax=fig.add_subplot(gs[:,2]);populations(ax,2)
    ax.set_title('One-arm target band\n51.4 ± 5° at 105 °C',loc='left',pad=10,linespacing=1.4)
    # Avoid a duplicated sensitivity annotation in this larger panel.
    for t in list(ax.texts):
        if t.get_text().startswith('Thin bars: ±'):t.remove()
    fig.text(.015,.98,'a',weight='bold',fontsize=10,va='top');fig.text(.685,.98,'b',weight='bold',fontsize=10,va='top')
    save(fig,'All_linker_target_populations')

def convergence():
    p=ANA/'final_population_convergence.csv'
    if not p.exists():return
    with p.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(177/25.4,106/25.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.14,top=.92,hspace=.6,wspace=.35)
    for ax,l in zip(axs.ravel(),ORDER):
        for j,seed in enumerate(['20261123','20261124']):
            rr=[r for r in rows if r['linker']==l and r['seed']==seed]
            xx=[int(r['n']) for r in rr]; yy=[float(r['arm0_lower_valid_event'])*100 for r in rr]
            ax.plot(xx,yy,marker=['o','s'][j],ms=3,lw=.9,color=C[l],
                    mfc=C[l] if j==0 else 'white',label=f'Integration {j+1}')
        ax.set(xscale='log',xlabel='Integration samples',ylabel='Target-band probability (%)',title=l)
        ax.legend(frameon=False,loc='best',fontsize=6.8);clean(ax)
    save(fig,'All_linker_integration_convergence')

def validation():
    with (ANA/'final_model_validation.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(177/25.4,111/25.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.14,top=.91,hspace=.58,wspace=.34)
    stats=[]
    for ax,l in zip(axs.ravel(),ORDER):
        rr=[r for r in rows if r['linker']==l]
        x=np.array([float(r['observed_energy_kcal_mol']) for r in rr]);y=np.array([float(r['predicted_energy_kcal_mol']) for r in rr])
        independent=np.array([r['independent_of_final_training'].lower()=='true' for r in rr])
        low=min(x.min(),y.min(),0);high=max(x.max(),y.max());pad=max(.03,(high-low)*.09)
        ax.plot([low-pad,high+pad],[low-pad,high+pad],color='#A3A7AA',lw=.7,zorder=0)
        ax.scatter(x[~independent],y[~independent],s=19,facecolors='white',edgecolors=C[l],linewidths=.8,label='Sequential pre-label test')
        ax.scatter(x[independent],y[independent],s=23,c=C[l],edgecolors='white',linewidths=.3,label='Final-model holdout')
        ax.set(xlim=(low-pad,high+pad),ylim=(low-pad,high+pad),title=l,
               xlabel=r'DFT energy (kcal mol$^{-1}$)',ylabel=r'Predicted energy (kcal mol$^{-1}$)')
        err=y-x;rmse=float(np.sqrt(np.mean(err**2)))
        ax.text(.04,.96,f'n = {len(rr)}; RMSE = {rmse:.3f}',transform=ax.transAxes,va='top',fontsize=7)
        clean(ax)
        for mask,label in [(~independent,'Sequential pre-label tests'),(independent,'Final-model holdouts')]:
            if mask.any():stats.append({'linker':l,'test':label,'n':int(mask.sum()),'rmse_kcal_mol':float(np.sqrt(np.mean(err[mask]**2))),
                                       'mae_kcal_mol':float(np.mean(abs(err[mask]))),'max_abs_kcal_mol':float(max(abs(err[mask])))})
    fig.legend(*axs.ravel()[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.0))
    save(fig,'Solvent_model_prediction_tests')
    with (HERE/'final_validation_statistics.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)

def main():
    with (HERE/'final_target_costs.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(TARGET[0]));w.writeheader();w.writerows(TARGET)
    strip();observations();densities();convergence();validation()
    inputs=[ANA/'final_population_summary.json',ANA/'final_angle_histograms.csv',
            ANA/'final_population_convergence.csv',ANA/'final_model_validation.csv',
            canonical,OLD/'solvent_target_summary.csv']
    inputs += [ANA/f'target_search/{l}_target.json' for l in ORDER]
    own_names=['Figure1e_solvent_comparison','Solvent_DFT_targets',
               'All_linker_target_populations','All_linker_integration_convergence',
               'Solvent_model_prediction_tests']
    own_outputs=[HERE/f'{name}.{ext}' for name in own_names for ext in ['svg','pdf','png']]
    own_outputs += [HERE/'final_target_costs.csv',HERE/'final_validation_statistics.csv']
    (HERE/'plot_source_manifest.json').write_text(json.dumps({
        'inputs':[{'path':str(p),'sha256':sha(p)} for p in inputs],
        'outputs':{p.name:sha(p) for p in own_outputs},
        'no_gas_or_AIMNet2_energies_plotted':True,'probability_sensitivity_is_not_CI':True,
        'bars_and_symbols_are_not_transition_state_barriers':True},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Exported final solvent-only figures and source tables.')
if __name__=='__main__':main()
