with open(r'D:\aaa_graduate_design\defense\newcifar10\aasd_smoothing_system\adv_samples\test\costs_smooth_grad\clean_eps0.1_certify_results.txt', 'r') as f:
    lines = f.readlines()[:20]
    for line in lines:
        print(line.strip())
