import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt
import time


def bvp_test(init1_point=[-2, -2, 0.1],goal=[2.5,2.5],y_init=[]):
    #y[0]---------x_1
    #y[1]---------x_2
    #y[2]---------x_3
    #y[3]---------lam_1
    #y[4]---------lam_2
    #y[5]---------lam_3
    #y[6]---------v

    init_point=[init1_point[0]-goal[0],init1_point[1]-goal[1],init1_point[2]]

    k2=4
    k1=3 #for Q
    goal_r1=1.0
    goal_r=0.5

    def fun(x, y):
        
        return np.vstack((-0.5*np.cos(y[2])*np.cos(y[2])*y[3]-0.5*np.cos(y[2])*np.sin(y[2])*y[4], 
        -0.5*np.cos(y[2])*np.sin(y[2])*y[3]-0.5*np.sin(y[2])*np.sin(y[2])*y[4], 
        -0.5*y[5],
        -np.exp(-k1*(y[0]*y[0]+y[1]*y[1]-goal_r1*goal_r1))/np.power((np.exp(-k1*(y[0]*y[0]+y[1]*y[1]-goal_r1*goal_r1))+1),2)*2*k1*y[0],
        -np.exp(-k1*(y[0]*y[0]+y[1]*y[1]-goal_r1*goal_r1))/np.power((np.exp(-k1*(y[0]*y[0]+y[1]*y[1]-goal_r1*goal_r1))+1),2)*2*k1*y[1],
        0.5*(y[4]*y[4]-y[3]*y[3])*np.sin(y[2])*np.cos(y[2])+0.5*y[3]*y[4],
        -1/(1+np.exp(-k1*(y[0]*y[0]+y[1]*y[1]-goal_r*goal_r))) -0.25*y[5]*y[5] -0.25*np.power(np.cos(y[2])*y[3]+np.sin(y[2])*y[4],2) ))
    
    def bc(ya, yb):    
        return np.array([ya[0]-init_point[0],
        ya[1]-init_point[1],
        ya[2]-init_point[2],
        yb[3]-2*k2*yb[0],       
        yb[4]-2*k2*yb[1],    
        yb[5],
        yb[6]-k2*yb[0]*yb[0]-k2*yb[1]*yb[1],
        ])

    if y_init==[]:
        x = np.linspace(0, 5, 1000)
        y = np.zeros((7, x.size))
        x_plot = np.linspace(0, 5, 1000)

        y[0]= np.linspace(init_point[0], 0, 1000)
        y[1]= np.linspace(init_point[1], 0, 1000)
        y[6] = np.linspace(15, 0, 1000)

        y[2]= 0.25*np.pi
        y[3]= 0 #+2 -> -2
        y[4]= 0 #+2 -> -2

    else:
        leng=len(y_init[0])
        x = np.linspace(0, leng/100, leng)
        y = np.zeros((7, x.size))
        x_plot = np.linspace(0, leng/100, leng)
        
        y[0]= np.linspace(init_point[0], 0, leng)
        y[1]= np.linspace(init_point[1], 0, leng)
        y[6] = np.linspace(y[6][0], 0, leng)

        y[2]= np.mean(y_init[2])
        y[5]= np.mean(y_init[5])
        y[3]= y_init[3][0]
        y[4]= y_init[4][0]
        
        '''
        x = np.linspace(0, len(y_init[0])/100, len(y_init[0]))
        y = np.zeros((7, x.size))
        x_plot = np.linspace(0, len(y_init[0])/100, len(y_init[0]))
        y[0]= y_init[0]-goal[0]
        y[1]= y_init[1]-goal[1]
        y[2]= y_init[2]
        y[3]= y_init[3]
        y[4]= y_init[4]
        y[5]= y_init[5]
        y[6]= y_init[6]
        '''

    res = solve_bvp(fun, bc, x, y, max_nodes=2000, tol=1e-3) 
    '''
    plt.plot(x_plot, res.sol(x_plot)[6], label='v')

    print(res.sol(x_plot)[2])

    plt.legend()
    plt.xlabel("x")
    plt.show()
    '''

    x_plot1=res.sol(x_plot)[0]+goal[0]
    y_plot1=res.sol(x_plot)[1]+goal[1]
    theta_plot1=res.sol(x_plot)[2]
    v_plot1=res.sol(x_plot)[6]
    t_plot2=[]
    x_plot2=[]
    y_plot2=[]
    v_plot2=[]
    stop_i=0
    v_stop=0
    for i in range(len(x_plot1)):
        if (x_plot1[i]-goal[0])*(x_plot1[i]-goal[0])+(y_plot1[i]-goal[1])*(y_plot1[i]-goal[1])>goal_r*goal_r:
            t_plot2.append(x_plot[i])
            x_plot2.append(x_plot1[i])
            y_plot2.append(y_plot1[i])
            v_plot2.append(v_plot1[i])
        else:
            t_plot2.append(x_plot[i])
            x_plot2.append(x_plot1[i])
            y_plot2.append(y_plot1[i])
            v_plot2.append(v_plot1[i])
            if stop_i==0:
                stop_i=i
                v_stop=v_plot2[-1]
    
    print('time_motion:')
    #print(stop_i/100)
    v_plot2=v_plot1-v_stop+0.5

    success=0
    print(res.success)
    if stop_i==0:
        success=0
    elif stop_i>5:
        success=1

    train_x=[]
    train_y=[]
    for i in range(stop_i+1):
        train_x.append([ x_plot2[i], y_plot2[i], res.sol(x_plot)[2][i]])
        train_y.append([ v_plot2[i] ])
    
    #x_plot111 = np.linspace(0, leng/100, leng)
    #print(np.array(y_init)[])
    #print(train_y)
    #print(res.sol(x_plot111)[])
    #input()
    
    # plt.plot(x_plot1, y_plot1)
    # plt.show()
    # print('hh')
    # plt.plot(np.array(y_init)[0], np.array(y_init)[1])
    # plt.show()
    
    '''
    plt.plot(x_plot1,v_plot1)
    plt.show()
    '''
    #print(theta_plot1)
    
    #print(train_y)
    #print(train_x)
    
    '''
    plt.plot(x_plot1,v_plot1)
    plt.show()

    
    print('trajectory')
    plt.plot(x_plot2, y_plot2)
    plt.show()

    plt.plot(x_plot2,v_plot2)
    plt.show()

    plt.plot(t_plot2,v_plot2)
    plt.show()
    '''

    train_x1=[]
    train_y1=[]
    for i in range(len(train_x)):
        if i%2==0:
            train_x1.append(train_x[i])
            train_y1.append(train_y[i])


    print("trajectory_state",len(train_x1))
    return train_x1,train_y1,success,res.success

if  __name__ == '__main__':
    time_start=time.time()
    train_x,train_y,success,success1=bvp_test()
    time_end=time.time()
    print('time cost:   ',str(time_end-time_start),'s')
    #print(train_x)
    #print(train_y)
    #print(len(train_y))
