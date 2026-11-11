"""Apply the same original-energy local roll diagnostic to the three nearby views."""
from analysis.lines.diagnose_near52104 import *

def main():
    folder=DATA/'joint_refine_result_two_stage/raw_original/stage2'
    cache=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    cams={int(r['frame_id']):r for r in np.load(folder/'refined_frames.npy',allow_pickle=True)}
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'));pitch=ResultPitch.read(model)
    with (OUT/'point_audit.csv').open(encoding='utf-8-sig',newline='') as fp:points=list(csv.DictReader(fp))
    output={}
    for fid in (52006,52038,52055):
        q=np.array([[float(r['paint_x']),float(r['paint_y'])] for r in points
                    if r['case']=='raw_original' and int(r['frame_id'])==fid and r['group']=='fit' and r['paint_x']])
        output[fid]=production_subblock_probe(cache,cams,model,pitch,fid,q,local_roll_only=True)
        output[fid]['pan_deg']=float(np.rad2deg(cams[fid]['camera_params'][1]))
        output[fid]['focal_px']=float(cams[fid]['K'][0,0])
        (OUT/'production_energy_neighbors.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
        print(fid,json.dumps(output[fid]['runs']['ptz_plus_local_roll']),flush=True)

if __name__=='__main__':main()
