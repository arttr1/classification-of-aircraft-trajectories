"""Run in Colab: python -m unittest discover -s tests -v."""
import json, sys, tempfile, unittest
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trajectory import analyze, load_tracks, Config


def points(n=60):
    start=datetime(2025,1,1)
    return [dict(id='test',origin_time=start.isoformat(),time=(start+timedelta(seconds=10*i)).isoformat(),latitude=55,longitude=37+i*.01,altitude_Ft=10000,groundSpeed_Kts=124) for i in range(n)]

class Tests(unittest.TestCase):
    def test_sort_order_is_not_anomaly(self):
        a=analyze(points());b=analyze(points()[::-1]);self.assertEqual(a['features'],b['features']);self.assertFalse(a['prediction']);self.assertFalse(a['rejected'])
    def test_return_spike(self):
        p=points();p[25]['latitude']+=.3;a=analyze(p)
        self.assertTrue(a['prediction']);self.assertIn('return_spike',a['reasons'])
    def test_large_gap_is_rejected(self):
        p=points();a=analyze(p[:20]+p[55:]);self.assertIn('large_gap',a['rejected'])
    def test_conflicting_same_time(self):
        p=points();p.append(dict(p[10],latitude=56));self.assertIn('conflicting_timestamps',analyze(p)['rejected'])
    def test_incomplete_height_optional(self):
        self.assertNotIn('endpoints_above_limit',analyze(points())['rejected']);self.assertIn('endpoints_above_limit',analyze(points(),Config(complete_only=True))['rejected'])
    def test_missing_and_zero(self):
        p=points();p[0]['altitude_Ft']=0;self.assertEqual(analyze(p)['features']['invalid_points'],0)
        p[0]['altitude_Ft']='NULL';self.assertIn('invalid_values',analyze(p)['rejected'])
    def test_two_json_layouts(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'array.json';b=Path(d)/'dict.json';p=points();a.write_text(json.dumps(p));b.write_text(json.dumps({'test':p}));self.assertEqual(load_tracks(a),load_tracks(b))
    def test_smooth_turn(self):
        import math
        p=points()
        for i,r in enumerate(p):
            angle=i*math.pi/120;r['latitude']=55+.05*math.sin(angle);r['longitude']=37+.09*(1-math.cos(angle));r['groundSpeed_Kts']=30
        a=analyze(p);self.assertFalse(a['prediction']);self.assertNotIn('return_spike',a['reasons'])

if __name__=='__main__':unittest.main()
