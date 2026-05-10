import pickle

# 检查检测器结构
with open('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_l2_smoothed/knn_detector_l2_smoothed.pkl', 'rb') as f:
    knn = pickle.load(f)
print('knn_detector_l2_smoothed 类型:', type(knn))
if isinstance(knn, dict):
    print('字典键:', list(knn.keys()))
