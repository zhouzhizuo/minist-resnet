import pickle

knn = pickle.load(open('detectors_l2/knn_detector_l2.pkl', 'rb'))
zscore = pickle.load(open('detectors_l2/zscore_detector_l2.pkl', 'rb'))

print('=== KNN Detector ===')
print('Type:', type(knn))
if hasattr(knn, '__dict__'):
    print('Attributes:', knn.__dict__)
else:
    print('Is dict:', isinstance(knn, dict))
    if isinstance(knn, dict):
        for k, v in knn.items():
            print(f'  {k}: {type(v).__name__}', end='')
            if hasattr(v, 'shape'):
                print(f', shape={v.shape}', end='')
            elif hasattr(v, '__len__'):
                print(f', len={len(v)}', end='')
            print()
    else:
        print('  Content:', knn)

print()
print('=== Z-score Detector ===')
print('Type:', type(zscore))
print('Keys:', list(zscore.keys()))
for k, v in zscore.items():
    print(f'  {k}:', end='')
    if isinstance(v, (int, float)):
        print(f' {v}')
    elif hasattr(v, 'shape'):
        print(f' shape={v.shape}')
    else:
        print(f' {type(v).__name__}')