"""Independent geometry and output checks for the two-shared-angle pan-axis experiment.

The reference transform deliberately does not import the experiment's parser.  It
preserves the old optical center and rotates camera-to-world attitude in world
coordinates.  Tests are evidence for implementation consistency, not a physical
measurement of the tripod or a full calibration observability proof.
"""
import argparse
import copy
import importlib
import json
import hashlib
import os
import sys
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import numpy as np
from scipy.spatial.transform import Rotation
import utils
from joinestimate.geometry.pitch_geometry import global_world, segment_world, circle_world
from joinestimate.geometry.pitch_result import ResultPitch
from unittest.mock import patch
from analysis.geometry.pan_axis_tilt import AxisTiltParser, axis_rotation, world_camera_angles

DATA = Path('D:/work_data/virtualAds_data')
OUT = DATA/'joint_refine_result_axis_tilt/model_checks'
CASES = ('raw_original', 'mount_plus')


def reference_base_rotation(tilt_deg):
    return Rotation.from_rotvec(np.deg2rad([*tilt_deg, 0.])).as_matrix()


def reference_w2c(w2c, tilt_deg):
    """B is world orientation of the base, with C unchanged in pitch coordinates."""
    original = np.asarray(w2c, dtype=float)
    center = -original[:3, :3].T @ original[:3, 3]
    out = original.copy()
    out[:3, :3] = original[:3, :3] @ reference_base_rotation(tilt_deg).T
    out[:3, 3] = -out[:3, :3] @ center
    return out


def effective_camera_angles(w2c):
    """fovy is unaffected; return world-up effective pan/elevation/optical roll in deg."""
    camera_to_world = np.asarray(w2c)[:3, :3].T
    direction = camera_to_world[:, 2]
    elevation = np.arccos(np.clip(direction[2], -1., 1.))
    azimuth = np.arctan2(-direction[0], -direction[1])
    center = -np.asarray(w2c)[:3, :3].T @ np.asarray(w2c)[:3, 3]
    zero = utils.get_tripod_camera_w2c(elevation, azimuth, center, 0.)[:3, :3].T
    local = zero.T @ camera_to_world
    roll = np.arctan2(local[0, 1], local[0, 0])
    return np.rad2deg([azimuth, elevation, roll])


def geometry_assertions(saved, pitch):
    """Independent canonical map, with two iteration-like dimension visits and return."""
    kw = saved['estimate_kwargs']
    gb = kw['gb_matching_dict']
    original = copy.deepcopy((gb, kw['paired_lines_lst']))
    states = []
    for length, width in ((pitch.length_m, pitch.width_m), (103.3, 66.1),
                          (pitch.length_m, pitch.width_m)):
        xyz = np.vstack([global_world(p, ids, width, length)
                         for p, ids in zip(gb['pts3d'], gb['kpidx'], strict=True)])
        lines, circles = [], []
        for marks in kw['paired_lines_lst']:
            for label, item in marks.items():
                if 'circle' in label:
                    center, radius = circle_world(item['3d_circle'], width, length)
                    circles.append(np.r_[center, radius])
                else:
                    lines.append(segment_world(item['3d_line'], width, length))
        states.append((xyz, np.asarray(lines), np.asarray(circles)))
    for first, returned in zip(states[0], states[2], strict=True):
        np.testing.assert_array_equal(first, returned)
    assert np.max(abs(states[1][0]-states[0][0])) > 0.
    # Canonical observations and nominal coordinates remain immutable.
    before_gb, before_marks = original
    for a, b in zip(gb['pts3d'], before_gb['pts3d'], strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(kw['paired_lines_lst'], before_marks, strict=True):
        for label in a:
            np.testing.assert_array_equal(a[label]['2d_pts'], b[label]['2d_pts'])
            np.testing.assert_array_equal(a[label]['3d_line'], b[label]['3d_line'])
    return dict(canonical_input_not_mutated=True, repeated_dimension_visit_exact=True,
                max_global_change_m=float(np.max(abs(states[1][0]-states[0][0]))),
                max_line_change_m=float(np.max(abs(states[1][1]-states[0][1]))),
                max_circle_change_m=float(np.max(abs(states[1][2]-states[0][2]))))


def orientation_capacity(cameras, tripod):
    """Pose-only rank after removing each frame's pan/elevation, with degrees equal scale."""
    blocks=[]
    step=1.e-4
    for c in cameras:
        params = np.asarray(c['camera_params'])
        base = np.asarray(c['w2c'])[:3, :3].T
        cols=[]
        for column in range(5):
            def pose(sign):
                current = params.copy()
                trip = np.asarray(tripod).copy()
                axis = np.zeros(2)
                if column < 2:
                    current[column+1] += np.deg2rad(sign*step)
                elif column == 2:
                    trip[3] += sign*step
                else:
                    axis[column-3] += sign*step
                W = utils.parse_params((1080, 1920), current, trip, np.asarray(c['distort_params']) if 'distort_params' in c else None)[1]
                R = reference_w2c(W, axis)[:3, :3].T
                return Rotation.from_matrix(base.T@R).as_rotvec()
            cols.append((pose(1.)-pose(-1.))/(2.*step))
        J=np.column_stack(cols)
        nuisance=J[:,:2]
        blocks.append((np.eye(3)-nuisance@np.linalg.pinv(nuisance))@J[:,2:])
    design=np.vstack(blocks)
    _,s,vt=np.linalg.svd(design,full_matrices=False)
    return dict(description='Pose-only Jacobian, columns [shared roll, base x tilt, base y tilt], after eliminating independent pan/elevation columns. Excludes image evidence, focal, lens, tripod and pitch couplings.',
                singular_values=s.tolist(),condition=float(s[0]/s[-1]),
                weakest_right_vector_roll_baseX_baseY=vt[-1].tolist(),
                pan_range_deg=[float(min(np.rad2deg(c['camera_params'][1]) for c in cameras)),
                               float(max(np.rad2deg(c['camera_params'][1]) for c in cameras))])


def check_case(case):
    folder=DATA/'joint_refine_result_two_stage'/case/'stage2'
    saved=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    cams=list(np.load(folder/'refined_frames.npy',allow_pickle=True))
    by_id={int(c['frame_id']):c for c in cams}
    pitch=ResultPitch.read(model)
    angle=np.array([.35,-.25])
    B=reference_base_rotation(angle)
    center_errors=[]; zero_errors=[]; ortho=[]; dets=[]; pixel_changes=[]; roll_roundtrip=[]; pan_axis_errors=[]
    for i,c in enumerate(cams):
        W=np.asarray(c['w2c']); changed=reference_w2c(W,angle)
        zero_errors.append(np.max(abs(reference_w2c(W,[0.,0.])-W)))
        center=-W[:3,:3].T@W[:3,3]
        center_errors.append(np.linalg.norm(-changed[:3,:3].T@changed[:3,3]-center))
        ortho.append(np.max(abs(changed[:3,:3]@changed[:3,:3].T-np.eye(3))))
        dets.append(abs(np.linalg.det(changed[:3,:3])-1.))
        world=pitch.anchors(saved['estimate_kwargs']['gb_matching_dict']['pts3d'][i],
                            saved['estimate_kwargs']['gb_matching_dict']['kpidx'][i])
        before=utils.project(world,c['K'],W,c['dist_coeffs'])
        after=utils.project(world,c['K'],changed,c['dist_coeffs'])
        pixel_changes.extend(np.linalg.norm(after-before,axis=1))
        angles=effective_camera_angles(changed)
        rebuilt=utils.get_tripod_camera_w2c(np.deg2rad(angles[1]),np.deg2rad(angles[0]),center,angles[2])
        roll_roundtrip.append(np.max(abs(rebuilt-changed)))
        # Increasing old azimuth rotates about the negative vertical axis.
        h=1.e-6
        camera=np.asarray(c['camera_params']).copy()
        ds=[]
        for sign in (1.,-1.):
            cp=camera.copy();cp[1]+=sign*h
            old=utils.parse_params((1080,1920),cp,np.asarray(model['tripod_params']),np.asarray(model['distort_params']))[1]
            ds.append(reference_w2c(old,angle)[:3,:3].T[:,2])
        direction=changed[:3,:3].T[:,2]
        pan_axis_errors.append(np.linalg.norm((ds[0]-ds[1])/(2*h)+np.cross(B@[0.,0.,1.],direction)))
    sift_changes=[]
    graph=saved['estimate_kwargs']['loc_matching_dict']
    for (first,second),(p,q) in graph.items():
        a,b=cams[first],cams[second]
        for source,destination,pts in ((a,b,p),(b,a,q)):
            xyz,_=utils.unproject(pts,source['K'],source['w2c'],source['dist_coeffs'],grounding=False)
            baseline=utils.project(xyz,destination['K'],destination['w2c'],destination['dist_coeffs'])
            xyz2,_=utils.unproject(pts,source['K'],reference_w2c(source['w2c'],angle),source['dist_coeffs'],grounding=False)
            updated=utils.project(xyz2,destination['K'],reference_w2c(destination['w2c'],angle),destination['dist_coeffs'])
            sift_changes.extend(np.linalg.norm(updated-baseline,axis=1))
    checks=dict(zero_angle_max_w2c_abs=float(max(zero_errors)),optical_center_max_delta_m=float(max(center_errors)),
                rotation_orthogonality_max_abs=float(max(ortho)),rotation_det_max_abs_error=float(max(dets)),
                effective_roll_pose_roundtrip_max_abs=float(max(roll_roundtrip)),pan_axis_derivative_max_error=float(max(pan_axis_errors)),
                nonzero_base_ground_projection_mean_change_px=float(np.mean(pixel_changes)),
                nonzero_base_ground_projection_max_change_px=float(max(pixel_changes)),
                nonzero_base_sift_projection_max_change_px=float(max(sift_changes)),
                nonzero_base_sift_projection_mean_change_px=float(np.mean(sift_changes)),
                test_base_tilt_deg=angle.tolist())
    assert checks['zero_angle_max_w2c_abs'] < 1.e-10
    assert checks['optical_center_max_delta_m'] < 1.e-10
    assert checks['rotation_orthogonality_max_abs'] < 1.e-12
    assert checks['rotation_det_max_abs_error'] < 1.e-12
    assert checks['effective_roll_pose_roundtrip_max_abs'] < 1.e-10
    assert checks['pan_axis_derivative_max_error'] < 1.e-8
    assert checks['nonzero_base_ground_projection_mean_change_px'] > 1.
    assert checks['nonzero_base_sift_projection_max_change_px'] < 1.e-8
    checks['geometry']=geometry_assertions(saved,pitch)
    checks['orientation_capacity']=orientation_capacity(cams,model['tripod_params'])
    # Compare the implementation under test to the independent derivation above.
    implementation_pose_errors=[]; implementation_angle_errors=[]; exact_zero=True
    parser=AxisTiltParser(angle)
    for c in cams:
        K,W,D=parser((1080,1920),c['camera_params'],model['tripod_params'],model['distort_params'])
        expected=reference_w2c(c['w2c'],angle)
        implementation_pose_errors.append(float(np.max(abs(W-expected))))
        implementation_angle_errors.append(float(np.max(abs(world_camera_angles(W)-effective_camera_angles(W)))))
        np.testing.assert_array_equal(K,c['K'])
        np.testing.assert_array_equal(D,c['dist_coeffs'])
        zero_parser=AxisTiltParser()
        zero_K,zero_W,zero_D=zero_parser((1080,1920),c['camera_params'],model['tripod_params'],model['distort_params'])
        exact_zero &= bool(np.array_equal(zero_K,c['K']) and np.array_equal(zero_W,c['w2c']) and np.array_equal(zero_D,c['dist_coeffs']))
    assert max(implementation_pose_errors)<1.e-10
    assert max(implementation_angle_errors)<1.e-10
    assert exact_zero
    checks['implementation_api']=dict(max_pose_abs_error_to_reference=float(max(implementation_pose_errors)),
                                      max_world_angle_error_deg=float(max(implementation_angle_errors)),
                                      zero_parser_bitwise_identical_to_saved_stage2=exact_zero)
    checks['production_objective']=objective_checks(folder,model)
    return checks


def objective_checks(folder, model):
    from analysis.geometry.fit_pan_axis_tilt import warm_start, build_problem
    _, saved=warm_start(folder)
    problem,geometry,z0,convert,nodes,core,wcol,lcol,pattern,scale,hist,near=build_problem(saved,folder)
    parser=AxisTiltParser()
    def evaluate(z,axis):
        parser.set_tilt(axis)
        geometry.set_dimensions(z[wcol],z[lcol])
        return problem.residual(convert(z[:core]))*scale
    with patch.object(utils,'parse_params',parser):
        baseline=evaluate(z0,[0.,0.])
        cost=float(.5*baseline@baseline)
        np.testing.assert_allclose(cost,model['cost'],rtol=1.e-10,atol=1.e-7)
        trial=z0.copy();trial[wcol]=66.1;trial[lcol]=103.3
        changed=evaluate(trial,[.35,-.25])
        returned=evaluate(z0,[0.,0.])
        np.testing.assert_array_equal(baseline,returned)
        # Axis columns do not touch relative SIFT, mount-roll penalty or its prior.
        outside=~np.isin(problem.labels,('global','straight','arc'))
        within=~outside
        h=1.e-3
        derivative_outside=[]; derivative_within=[]; difference_outside=[]
        for column in range(2):
            plus=np.array([.35,-.25]);minus=plus.copy()
            plus[column]+=h;minus[column]-=h
            rp=evaluate(z0,plus);rm=evaluate(z0,minus)
            d=(rp-rm)/(2*h)
            derivative_outside.append(float(np.max(abs(d[outside]))))
            derivative_within.append(float(np.max(abs(d[within]))))
            difference_outside.append(float(np.max(abs(rp[outside]-rm[outside]))))
    assert max(difference_outside)<1.e-8
    assert min(derivative_within)>1.
    return dict(initial_cost=cost,recorded_stage2_cost=model['cost'],
                dimension_trial_then_return_bitwise_identical=True,
                new_axis_columns_sparsity_outside_max_difference=difference_outside,
                new_axis_columns_outside_max_derivative_per_deg=derivative_outside,
                new_axis_columns_within_max_derivative_per_deg=derivative_within,
                note='Outside means SIFT plus existing mount-roll/prior residuals; finite differences only contain floating-point roundoff there.')


def _assert_tree_equal(left, right):
    if isinstance(left, dict):
        assert left.keys()==right.keys()
        for key in left:_assert_tree_equal(left[key],right[key])
    elif isinstance(left,(tuple,list)):
        assert type(left)==type(right) and len(left)==len(right)
        for a,b in zip(left,right,strict=True):_assert_tree_equal(a,b)
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    else:assert left==right,(left,right)


def audit_outputs():
    """Check final files against both canonical input and independently rebuilt poses."""
    from analysis.geometry.fit_pan_axis_tilt import build_problem
    root=OUT.parent
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    result={}
    frames_by_case={}
    for case in CASES:
        source=Path(plan['sources'][case]['folder'])
        for name,expected in plan['sources'][case]['sha256'].items():
            assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected
        old=np.load(source/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
        old_model=json.loads((source/'model.json').read_text(encoding='utf-8'))
        old_frames={int(c['frame_id']):c for c in np.load(source/'refined_frames.npy',allow_pickle=True)}
        variants={}
        for variant in ('baseline_refit','axis_tilt'):
            folder=root/case/variant
            model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
            saved=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
            kw=saved['estimate_kwargs']
            for key,value in old['estimate_kwargs'].items():
                if key not in ('camera_params_init','tripod_params_init','distort_params_init'):
                    _assert_tree_equal(value,kw[key])
            for key in ('frame_ids','near_weight_reference','loc_residual_weights'):
                _assert_tree_equal(old[key],saved[key])
            assert (folder/'near_weights.csv').read_bytes()==(source/'near_weights.csv').read_bytes()
            with np.load(source/'refined_result.npz') as n:
                for key,field in (('camera_params_init','camera_params'),('tripod_params_init','tripod_params'),('distort_params_init','distort_params')):
                    np.testing.assert_array_equal(kw[key],n[field])
                assert saved['pitch_width_options']['width_m']==float(n['pitch_width_m'])
                assert saved['pitch_width_options']['length_m']==float(n['pitch_length_m'])
            frames=list(np.load(folder/'refined_frames.npy',allow_pickle=True))
            assert len(frames)==52 and [int(c['frame_id']) for c in frames]==old['frame_ids']
            with np.load(folder/'refined_result.npz') as n:
                arrays={name:n[name].copy() for name in n.files}
            a=np.asarray(model['pan_axis_tilt_deg'])
            parser=AxisTiltParser(a)
            np.testing.assert_array_equal(a,arrays['pan_axis_tilt_deg'])
            np.testing.assert_array_equal(a,saved['pan_axis_tilt_fitted_deg'])
            np.testing.assert_allclose(axis_rotation(a),model['base_rotation_matrix'],rtol=0,atol=1.e-15)
            np.testing.assert_allclose(axis_rotation(a)@[0.,0.,1.],model['pan_axis_unit_world'],rtol=0,atol=1.e-15)
            max_pose=max_intrinsic=max_distortion=max_center=max_angles=0.
            roll_changes=[]; angle_records=[]
            for i,c in enumerate(frames):
                np.testing.assert_array_equal(c['camera_params'],arrays['camera_params'][i])
                K,W,D=parser(kw['resolution'],arrays['camera_params'][i],arrays['tripod_params'],arrays['distort_params'])
                max_pose=max(max_pose,float(np.max(abs(W-c['w2c']))))
                max_intrinsic=max(max_intrinsic,float(np.max(abs(K-c['K']))))
                max_distortion=max(max_distortion,float(np.max(abs(D-c['dist_coeffs']))))
                center=-W[:3,:3].T@W[:3,3]
                max_center=max(max_center,float(np.max(abs(center-arrays['tripod_params'][:3]))))
                angles=effective_camera_angles(W)
                max_angles=max(max_angles,float(np.max(abs(angles-c['world_camera_angles_deg']))))
                np.testing.assert_allclose(angles,arrays['world_camera_angles_deg'][i],rtol=0,atol=1.e-10)
                np.testing.assert_allclose(c['effective_roll_deg'],angles[2],rtol=0,atol=1.e-10)
                change=float(angles[2]-effective_camera_angles(old_frames[int(c['frame_id'])]['w2c'])[2])
                roll_changes.append(change)
                if int(c['frame_id']) in (8442,39934,52006,52038,52055,52104,8773,151438):
                    angle_records.append(dict(frame=int(c['frame_id']),base_frame_pan_deg=float(np.rad2deg(c['camera_params'][1])),
                                              base_frame_tilt_deg=float(np.rad2deg(c['camera_params'][2])),
                                              world_pan_deg=float(angles[0]),world_tilt_deg=float(angles[1]),
                                              effective_roll_deg=float(angles[2]),effective_roll_delta_deg=change))
            assert max_pose<1.e-10 and max_center<1.e-10 and max_angles<1.e-10
            assert max_intrinsic==0 and max_distortion==0
            gb=kw['gb_matching_dict']
            world=np.concatenate([global_world(p,ids,model['width_m'],model['length_m'])
                                  for p,ids in zip(gb['pts3d'],gb['kpidx'],strict=True)])
            np.testing.assert_array_equal(world,arrays['gb_world_xyz'])
            assert float(arrays['pitch_width_m'])==model['width_m'] and float(arrays['pitch_length_m'])==model['length_m']
            values=build_problem(saved,source)
            problem,geometry,z0,convert,nodes,core,wcol,lcol,pattern,scale,hist,near=values
            assert len(problem.active)==164 and problem.active.all()
            with np.load(folder/'optimization_state.npz') as n:
                opt={name:n[name].copy() for name in n.files}
            expected_count=168 if variant=='axis_tilt' else 166
            assert model['parameter_count']==expected_count and len(opt['final_z'])==expected_count
            assert np.count_nonzero(opt['active_mask'])==0
            np.testing.assert_array_equal(opt['residual_labels'],problem.labels)
            np.testing.assert_array_equal(opt['residual_scale'],scale)
            np.testing.assert_array_equal(opt['initial_z'][:166],z0)
            params=convert(opt['final_z'][:core])
            parsed=problem.cameras_at(params)
            np.testing.assert_array_equal(parsed[0],arrays['camera_params'])
            np.testing.assert_array_equal(parsed[1],arrays['tripod_params'])
            np.testing.assert_array_equal(parsed[2],arrays['distort_params'])
            geometry.set_dimensions(opt['final_z'][wcol],opt['final_z'][lcol])
            with patch.object(utils,'parse_params',parser):
                residual=problem.residual(params)*scale
            np.testing.assert_allclose(residual,opt['residual'],rtol=1.e-9,atol=1.e-7)
            cost=float(.5*residual@residual)
            np.testing.assert_allclose(cost,model['cost'],rtol=1.e-12,atol=1.e-7)
            variants[variant]=dict(observations_and_energy_hyperparameters_exact=True,all_old_164_core_parameters_active=True,
                                    original_LW_active=True,new_axis_parameters=2 if variant=='axis_tilt' else 0,
                                    final_parameter_count=expected_count,no_active_bounds=True,source_stage2_unchanged=True,
                                    zero_angle_base_control=bool(np.array_equal(a,[0.,0.])),
                                    pose_reconstruction_max_abs=max_pose,center_reconstruction_max_abs_m=max_center,
                                    effective_angles_max_abs_error_deg=max_angles,global_world_coordinates_exact=True,
                                    cost_reproduced=cost,cost_drop_from_stage2=float(old_model['cost']-cost),
                                    axis_component_deg=a.tolist(),axis_angle_from_vertical_deg=float(np.linalg.norm(a)),
                                    effective_roll_change_min_max_deg=[float(min(roll_changes)),float(max(roll_changes))],
                                    effective_roll_change_mean_deg=float(np.mean(roll_changes)),focus_camera_angles=angle_records)
            if variant=='axis_tilt':frames_by_case[case]=frames
        result[case]=variants
    cross=[]
    for a,b in zip(frames_by_case[CASES[0]],frames_by_case[CASES[1]],strict=True):
        relative=np.asarray(a['w2c'])[:3,:3]@np.asarray(b['w2c'])[:3,:3].T
        cross.append(float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(relative).as_rotvec()))))
    result['between_case_final_world_rotation_difference_deg']=dict(mean=float(np.mean(cross)),maximum=float(max(cross)))
    result['interpretation']='The pose model is a valid tilted common pan-axis model. Axis components, mounting roll, optical center and metric field geometry remain coupled; between-initialization agreement does not establish measured mechanical angles. SIFT has no direct sensitivity to the common base rotation at fixed frame angles and a common center.'
    (OUT/'final_output_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CASES)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    result={case:check_case(case) for case in ((args.case,) if args.case else CASES)}
    (OUT/'independent_geometry_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if all((OUT.parent/case/variant/'model.json').exists() for case in CASES for variant in ('baseline_refit','axis_tilt')):
        audited=audit_outputs()
        print(json.dumps({'final_output_audit':'passed','cases':CASES,
                          'axis_angles_deg':{c:audited[c]['axis_tilt']['axis_angle_from_vertical_deg'] for c in CASES},
                          'effective_roll_deltas':{c:audited[c]['axis_tilt']['effective_roll_change_min_max_deg'] for c in CASES}},indent=2))


if __name__=='__main__':main()
