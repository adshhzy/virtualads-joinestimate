"""Inspect conditional two-axis convergence without altering any fitted output."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json
import sys
from unittest.mock import patch
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import numpy as np
from scipy.optimize import least_squares
import utils
from analysis.geometry.pan_axis_tilt import AxisTiltParser
from analysis.geometry.fit_pan_axis_tilt import build_problem

DATA=Path('D:/work_data/virtualAds_data')
ROOT=DATA/'joint_refine_result_axis_tilt'


def check(case):
    folder=ROOT/case/'axis_tilt'
    saved=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    source=Path(saved['source_stage2'])
    problem,geometry,z0,convert,nodes,core,wcol,lcol,pattern,scale,hist,near=build_problem(saved,source)
    with np.load(folder/'optimization_state.npz') as n:
        state=n['final_z'].copy()
    params=convert(state[:core])
    geometry.set_dimensions(state[wcol],state[lcol])
    parser=AxisTiltParser()
    def residual(axis):
        parser.set_tilt(axis)
        return problem.residual(params)*scale
    def central(axis,h):
        columns=[]
        for col in range(2):
            plus=axis.copy();minus=axis.copy()
            plus[col]+=h;minus[col]-=h
            columns.append((residual(plus)-residual(minus))/(2*h))
        return np.column_stack(columns)
    axis=state[-2:].copy()
    with patch.object(utils,'parse_params',parser):
        baseline=residual(axis)
        base_cost=float(.5*baseline@baseline)
        np.testing.assert_allclose(base_cost,model['cost'],rtol=1.e-12,atol=1.e-7)
        readings=[]
        for h in (1.e-4,1.e-3):
            J=central(axis,h)
            gradient=J.T@baseline
            H=J.T@J
            shift=-np.linalg.solve(H,gradient)
            proposal=residual(axis+shift)
            proposal_cost=float(.5*proposal@proposal)
            readings.append(dict(step_deg=h,central_gradient=gradient.tolist(),
                                 conditional_gauss_newton_shift_deg=shift.tolist(),
                                 proposed_cost=proposal_cost,cost_improvement=float(base_cost-proposal_cost)))
        perturbations=[]
        for h in (1.e-4,1.e-3,1.e-2):
            for col in range(2):
                for sign in (-1.,1.):
                    trial=axis.copy();trial[col]+=sign*h
                    r=residual(trial);cost=float(.5*r@r)
                    perturbations.append(dict(column=col,delta_deg=sign*h,cost=cost,cost_improvement=float(base_cost-cost)))
        fit=least_squares(residual,axis,jac=lambda x:central(x,1.e-3),bounds=([-3.,-3.],[3.,3.]),
                          x_scale='jac',max_nfev=30,ftol=1.e-11,xtol=1.e-11,gtol=1.e-8)
        after=residual(fit.x)
        cost=float(.5*after@after)
        return dict(case=case,scope='Conditional two-axis diagnostic only. All 166 old parameters fixed; no model or frame output changed.',
                    original_axis_deg=axis.tolist(),original_cost=base_cost,recorded_full_solver_optimality=model['optimality'],
                    central_differences=readings,small_perturbations=perturbations,
                    conditional_refit=dict(axis_deg=fit.x.tolist(),delta_deg=(fit.x-axis).tolist(),cost=cost,
                                           cost_improvement=float(base_cost-cost),relative_improvement=float((base_cost-cost)/base_cost),
                                           nfev=int(fit.nfev),njev=int(fit.njev),success=bool(fit.success),termination=str(fit.message)))


if __name__=='__main__':
    result={case:check(case) for case in ('raw_original','mount_plus')}
    out=ROOT/'model_checks/conditional_axis_gradient.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for case,data in result.items():
        print(case,json.dumps(data['conditional_refit']))
