import importlib.util, sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from osl.trajectory import endpoint_loss, trajectory_targets, trajectory_loss, coverage
from osl.trajectory_evaluate import TrajectoryMetrics

spec=importlib.util.spec_from_file_location('builder', Path(__file__).resolve().parents[1]/'scripts/osl/build_trajectory2s.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)

class TrajectoryTests(unittest.TestCase):
    def test_continuity_and_split_boundary(self):
        entities=[{'id':1,'time':i*200,'blob':{'frame_idx':i*5},'bb':[i,0,2,4],'labels':{'person':True}} for i in range(11)]
        source={'person_id':1,'source_time_ms':0,'frame':0,'target_frame':25,'target_time_ms':1000,'time_delta_seconds':1.0}
        sample=list(builder.make_records([source], {'entities':entities}, 51, 'train'))
        self.assertEqual(len(sample),1); self.assertEqual(sample[0]['trajectory_xy'][10], [11.,4.])
        self.assertEqual(list(builder.make_records([source], {'entities':entities[:-1]}, 51, 'train')),[])
        self.assertEqual(list(builder.make_records([source], {'entities':entities}, 50, 'train')),[])
        entities[4]['labels']['fully_occluded']=True
        self.assertEqual(list(builder.make_records([source], {'entities':entities}, 51, 'train')),[])
    def test_losses_and_cumulative_path(self):
        logits=torch.zeros(2,4,8,8,requires_grad=True)
        points=torch.stack([torch.stack([torch.arange(11)*4.+2,torch.full((11,),16.)],-1)]*2)
        q=trajectory_targets(logits,points,(32,64),1.0)
        self.assertTrue(torch.all(q[:,1:] >= q[:,:-1]))
        self.assertGreater(q[0,3,4,4],.5)
        loss=endpoint_loss(logits,points[:,[3,5,7,10]],(32,64),2.5)+trajectory_loss(logits,q)
        loss.backward(); self.assertTrue(torch.isfinite(logits.grad).all())
    def test_fixed_area_coverage_and_outside_mask(self):
        logits=torch.zeros(1,4,2,2);logits[:,:,0,0]=10
        points=torch.tensor([[[.5,.5]]*11]); visible=torch.ones(1,11,dtype=torch.bool);visible[0,3]=False
        result,area=coverage(logits,points,(2,2),'endpoint',.25,visible)
        self.assertEqual(area,.25); self.assertEqual(result['0.6s'],(0,0,1));self.assertEqual(result['1.0s'],(1,1,1))
    def test_ade_fde_consistency(self):
        logits=torch.zeros(1,4,2,2);logits[:,:,0,0]=10
        batch={'image':torch.zeros(1,3,2,2),'trajectory_original':torch.tensor([[[.5,.5]]*11]),'trajectory_unclipped':torch.tensor([[[.5,.5]]*11]),'trajectory_visible':torch.ones(1,11,dtype=torch.bool),'offset':torch.zeros(1,2),'scale':torch.ones(1,2)}
        metrics=TrajectoryMetrics('endpoint',.25);metrics.update(batch,logits)
        self.assertEqual(metrics.result()['ade_4_horizons_px'],0)
        self.assertEqual(metrics.result()['2.0s/endpoint_coverage'],1)

if __name__=='__main__': unittest.main()
