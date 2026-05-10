import pickle

with open('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_l2_smoothed/zscore_detector_l2_smoothed.pkl', 'rb') as f:
    zscore = pickle.load(f)
print('zscore_detector_l2_smoothed 类型:', type(zscore))
if isinstance(zscore, dict):
    print('字典键:', list(zscore.keys()))
    for k, v in zscore.items():
        print(f'  {k}: {type(v)}')
