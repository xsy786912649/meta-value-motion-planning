import matplotlib.pyplot as plt
import numpy as np
import math
import time
import scipy.linalg as la
from scipy.optimize import minimize
from functools import partial


import csv

list_value=[]
csv_reader = csv.reader(open("./obs_optimal_value_2.5_2.5_20.csv"))
for line in csv_reader:
    if line!=[]:
        list_value.append(line)

nx = 3   # number of state
nu = 2   # number of input
delta_t = 0.04  # time tick

animation = True

goal_point_x=2.5
goal_point_y=2.5
goal_r=0.5

initial_x0 = np.array([
        [-2.5],
        [-2.5],
        [ 0.25 * np.pi]
    ])

def main():
#----------------MPC------------------------------
    x = np.copy(initial_x0)

    time =3000
    t = np.arange(0, time+1, 1)
    xt = [0]*(time+1)
    yt = [0]*(time+1)
    thetat=[0]*(time+1)
    xt[0]=np.array(initial_x0[0]) 
    yt[0]=np.array(initial_x0[1]) 
    thetat[0]=np.array(initial_x0[2])


    Value=0
    for i in range(time):
        print("time (0.1s) :")
        print(i)
        ou, ov = reFMM_control(x)
        u = ou
        v= ov
        Value=Value+ delta_t *(1+float(u)*float(u)+float(v)*float(v))
        x = simulation(x, u, v)
        print("Value:")
        print(Value)

        if animation:
            plt.clf()
            px = float(x[0])
            py = float(x[1])
            theta = float(x[2])
            show_cart(px, py, theta)
            plt.xlim([-5.0, 5.0])
            plt.ylim([-5.0, 5.0])
            plt.pause(0.3)

            xt[i+1]=x[0]
            yt[i+1]=x[1]
            thetat[i+1]=x[2]

            if (xt[i+1]-goal_point_x)*(xt[i+1]-goal_point_x)+(yt[i+1]-goal_point_y)*(yt[i+1]-goal_point_y)<goal_r*goal_r:
                break




def simulation(x, u, v):
    x0= float(x[0])+delta_t*float(u)*np.cos(x[2])
    x1= float(x[1])+delta_t*float(u)*np.sin(x[2])
    x2= float(x[2])+delta_t*float(v)
    x = np.array([x0,x1,x2])
    return x



def reFMM_control(x0):
    if float(x0[2])> np.pi:
        x0[2]=x0[2]-2*np.pi
    if float(x0[2])< -np.pi:
        x0[2]=x0[2]+2*np.pi


    
    distance=10
    value_control=[0,0,0,0,0,0]
    for state_value in list_value:
        tem_distant= (float(state_value[0])-x0[0])*(float(state_value[0])-x0[0])+(float(state_value[1])-x0[1])*(float(state_value[1])-x0[1])+(float(state_value[2])-x0[2])*(float(state_value[2])-x0[2])
        if tem_distant<distance:
            distance=tem_distant
            value_control=[float(state_value[0]),float(state_value[1]),float(state_value[2]),float(state_value[3]),float(state_value[4]),float(state_value[5])]
    ou=value_control[4]
    ov=value_control[5]
    
    print(ou)
    print(ov)
    return ou, ov

error_vt_last=0
error_theta_last=0
error_vt_s=0
error_theta_s=0


def get_nparray_from_matrix(x):
    """
    get build-in list from matrix
    """
    return np.array(x).flatten()



def flatten(a):
    return np.array(a).flatten()


def show_cart(px, py, theta):
    radius = goal_r
    long=0.2
    
    angles = np.arange(0.0, math.pi * 2.0, math.radians(3.0))
    ox = [radius * math.cos(a) for a in angles]
    oy = [radius * math.sin(a) for a in angles]

    c_x=np.arange(-long, +long, long*0.1)

    car_x= np.array([a*math.cos(theta) for a in c_x]) + px
    car_y= np.array([a*math.sin(theta) for a in c_x]) + py

    goal_x = np.copy(ox) + goal_point_x
    goal_y = np.copy(oy) + goal_point_y

    plt.plot(flatten(goal_x), flatten(goal_y), "-k") 
    plt.plot(flatten(car_x), flatten(car_y), "-k") 

    plt.title("x:" + str(round(px, 2)) + "y:" + str(round(py, 2))+ ", theta:" +
              str(round(math.degrees(theta), 2)))
    plt.xlim([-5.0, 5.0])
    plt.ylim([-5.0, 5.0])

    #plt.axis("equal")



if __name__ == '__main__':
    main()
