from probe import *
def train():
 d,tr,y=data()
 delta=y[:,[0,6]];disturb=y[:,[5,11]]
 target=delta-.08*disturb
 w,b,fit=ridge(xdata(d,'hm')[tr],target)
 fit.update(definition='R_D-R_42 minus .08 times absolute tanh of paired time change / 16 among joint successes.',
    ties_changed=np.count_nonzero(disturb,0).tolist())
 trans=np.array([[1,0],[0,0],[0,1]])
 export('C2','Terminal net utility with paired trajectory sensitivity cost, h+proposal and gate context',d,tr,'hm',[(trans@w,trans@b,'linear')],fit,['src/fit2.py','src/probe.py','plans/C2.md','results/probe.json'])
if __name__=='__main__':train()
