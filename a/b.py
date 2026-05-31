import numpy as np
from scipy import stats
#固定随机种子
np.random.seed(42)

control=np.random.normal(100,15,1000)
treatment=np.random.normal(101,15,1000)
 
t_stat,p_value=stats.ttest_ind(control,treatment)
print(f"p_value:{p_value:.4f}")
if p_value<0.05:
    print("拒绝原假设,认为实验结果显著")
else:
    print("接受原假设，认为实验结果不显著")